# Index-Arb Lab report

> Research and paper trading only. Not investment advice. Results on simulated data say nothing about live profitability; results on historical data are not a forecast.

## Run

- Data source: live; panel 1253 sessions x 104 tickers; last close 2026-12-21.
- Walk-forward: train 504 sessions, test 63, step 63; capital per key 1,000,000 USD (used by the impact model only).
- Trials counted in the ledger: 31 (every parameter set ever evaluated, per walk-forward setting, cost model and data set); candidate trials (config x key pairs, used to deflate per-key Sharpe): 916.
- Universe gate: posterior z >= 1.0 on the train window (see arblab/pipeline.py).
- Timing: row t is known at the close of t; a position decided at close t earns t -> t+1.
- Truncation invariance: all evaluated patterns pass.
- Data lookahead: dispersion, implied_corr_timing, sparse_basket_arb read index weights that are a static snapshot on this data; their candidates are refused.
- [equity] 1253 rows x 99 tickers, 2021-12-23 to 2026-12-21; NaN close share 0.0000%; weights cover 74.1% of SPY
-   basket vs index: corr 0.9764, beta 1.178, tracking error 5.49% a year
-   index_iv30 0.119 to 0.523; rate 0.0003 to 0.0546; synthetic basis max 0.00e+00 bps; ETF premium max 0.00e+00 bps
- [vol] 1253 rows x 5 tickers, 2021-12-23 to 2026-12-21; NaN close share 0.0000%; weights cover 15.6% of SPY
-   basket vs index: corr 0.8481, beta 1.240, tracking error 14.14% a year
-   index_iv30 0.119 to 0.523; rate 0.0003 to 0.0546; synthetic basis max 0.00e+00 bps; ETF premium max 0.00e+00 bps
-   iv30 min/last/max: AAPL 0.17/0.22/0.71, AMZN 0.23/0.30/0.68, GOOGL 0.21/0.34/0.65, GS 0.19/0.33/0.71, IBM 0.13/0.32/0.65
-   iv30 inside [0.1, 1.0]: 100.00% of cells; mean iv30 minus 21d realized: AAPL +0.031, AMZN +0.029, GOOGL +0.024, GS +0.029, IBM +0.024
- requested 100 stocks, kept 99, dropped 1
-   dropped GEV: short history: first bar 2024-03-27, 566 of 1253 sessions before it
-   largest missing shares among requested: GEV 45.17%, AAPL 0.00%, MSFT 0.00%, NVDA 0.00%, AMZN 0.00%
- vol panel: 0 sessions dropped for a stale or missing vol index, 0 cells forward filled (limit 3)
- panel ends 2026-12-21: the source has no usable index close yet for ['2026-12-22'] (holiday, or a null bar at fetch time)
- ticker to Yahoo symbol changes: {'BRK.B': 'BRK-B'}
- ES=F diagnostic (not in the panels): daily basis vs fair value std 92.1 bps, corr of basis change with next-day index return +0.57, with same-day index return -0.52
- market state (last, rows): dspx 34.43 (648), vix3m 19.89 (1253), vix9d 14.83 (1253), skew 150.70 (1253), vvix 87.38 (1253)
- check basket_index_corr_above_0.97: PASS
- check synthetic_basis_is_zero: PASS
- check etf_premium_is_zero: PASS
- check index_iv30_looks_like_vol: PASS
- check iv30_within_0.1_1.0: PASS
- equity panel skips cash_futures_basis (unmeasurable: Yahoo ES=F daily bars close later than the 16:00 ET cash index close, so a daily future versus cash basis is non-synchronous price noise. Needs synchronized intraday quotes. The panel carries a synthetic fair-value future, so this pattern has no signal.)
- equity panel skips dispersion (not meaningful on the equity panel)
- equity panel skips earnings_vol_rv (unavailable: earnings is None: no free earnings calendar with history)
- equity panel skips etf_nav_premium (unmeasurable: No history of the published ETF NAV in free daily data. Needs intraday ETF quotes against an intraday indicative NAV. The panel sets etf_nav = etf_price, so the premium is zero.)
- equity panel skips implied_corr_timing (not meaningful on the equity panel)
- equity panel skips index_rebalance (unavailable: index_events is None: no free feed of index adds and deletes with announce dates)
- equity panel skips parity_borrow (unavailable: implied_fwd_gap is None: needs option chains (Cboe refuses this client; use the snapshot store))
- equity panel skips skew_rv (unavailable: skew25 is None: needs option chains (Cboe refuses this client; use the snapshot store))
- equity panel skips vrp_index_hedged (not meaningful on the equity panel)
- vol panel skips cash_futures_basis (unmeasurable: Yahoo ES=F daily bars close later than the 16:00 ET cash index close, so a daily future versus cash basis is non-synchronous price noise. Needs synchronized intraday quotes. The panel carries a synthetic fair-value future, so this pattern has no signal.)
- vol panel skips earnings_vol_rv (unavailable: earnings is None: no free earnings calendar with history)
- vol panel skips etf_nav_premium (unmeasurable: No history of the published ETF NAV in free daily data. Needs intraday ETF quotes against an intraday indicative NAV. The panel sets etf_nav = etf_price, so the premium is zero.)
- vol panel skips index_rebalance (unavailable: index_events is None: no free feed of index adds and deletes with announce dates)
- vol panel skips lead_lag (not meaningful on the vol panel)
- vol panel skips parity_borrow (unavailable: implied_fwd_gap is None: needs option chains (Cboe refuses this client; use the snapshot store))
- vol panel skips residual_reversion (not meaningful on the vol panel)
- vol panel skips skew_rv (unavailable: skew25 is None: needs option chains (Cboe refuses this client; use the snapshot store))
- vol panel skips sparse_basket_arb (not meaningful on the vol panel)
- DATA LOOKAHEAD: index weights are a static snapshot (today's weights on every historical row), so patterns that read them know future index membership and weight drift. Flagged patterns (dispersion, implied_corr_timing, sparse_basket_arb) are scored in the scorecard but their candidates are refused by the scan.

## Pattern scorecard (out of sample, net of costs)

oos_sharpe, psr, dsr and net_bps_day describe the gated book; oos_sharpe_raw trades every key. pbo is the Probability of Backtest Overfitting across the parameter grid.

| pattern | family | data_lookahead | n_configs | n_keys | n_keys_traded | oos_gross_sharpe | oos_sharpe_raw | oos_sharpe | psr | dsr | net_bps_day | max_drawdown | pbo | alpha_half_life_days | capacity_usd |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| residual_reversion | statarb | no | 5 | 99 | 0 | -0.31 | -0.63 | 0.00 | 0.50 | 0.02 | 0.00 | 0.00 | 0.44 | n/a | 1.13e+07 |
| lead_lag | statarb | no | 5 | 86 | 12 | 0.21 | -0.24 | -0.34 | 0.29 | 0.01 | -0.24 | 0.05 | 0.56 | n/a | 1.36e+07 |
| sparse_basket_arb | statarb | yes | 6 | 1 | 1 | 0.40 | 0.29 | -0.23 | 0.34 | 0.01 | -0.35 | 0.11 | 0.31 | n/a | 4e+08 |
| dispersion | vol | yes | 5 | 5 | 5 | 0.88 | 0.08 | 0.08 | 0.55 | 0.03 | 0.43 | 0.29 | 0.74 | n/a | 95454.55 |
| implied_corr_timing | vol | yes | 5 | 1 | 1 | 1.14 | 0.12 | 0.09 | 0.56 | 0.03 | 0.44 | 0.17 | 0.22 | n/a | 3.2e+05 |
| vrp_index_hedged | vol | no | 5 | 5 | 2 | 0.11 | -0.45 | -0.40 | 0.23 | 0.00 | -3.29 | 0.35 | 0.35 | n/a | 95454.55 |

## Top 20 candidates

Tiers: PROMOTED = passes the FDR step and the Deflated Sharpe gate with a positive expected net edge; WATCH = positive expected net edge, gates not passed (unproven); BELOW_COST = expected net edge not positive, listed only to fill the table, not tradable. Order: tier first, then score.

All evaluated pairs by tier: 0 PROMOTED, 40 WATCH, 136 BELOW_COST, 7 refused (lookahead).
Listed: 0 PROMOTED, 20 WATCH, 0 BELOW_COST.

Nothing is promoted: no pair passes both gates.

| rank | tier | key | pattern | status | direction | signal_z | exp_net_bps_day | net_sharpe | psr | dsr | fdr_pass | promoted | capacity_usd | n_obs | score |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | WATCH | TXN | lead_lag | actionable | -1 | -0.57 | 0.31 | 0.75 | 0.90 | 0.03 | no | no | 1.84e+07 | 80 | 0.10 |
| 2 | WATCH | INTC | lead_lag | actionable | -1 | -0.57 | 0.31 | 0.41 | 0.75 | 0.01 | no | no | 6.18e+07 | 61 | 0.10 |
| 3 | WATCH | KLAC | lead_lag | actionable | -1 | -0.57 | 0.31 | 0.69 | 0.92 | 0.01 | no | no | 7.83e+06 | 70 | 0.09 |
| 4 | WATCH | ADI | lead_lag | actionable | -1 | -0.57 | 0.31 | 0.52 | 0.80 | 0.01 | no | no | 1.09e+07 | 77 | 0.09 |
| 5 | WATCH | NVDA | lead_lag | actionable | -1 | -0.57 | 0.31 | 0.60 | 0.87 | 0.01 | no | no | 2.71e+08 | 19 | 0.08 |
| 6 | WATCH | MRVL | lead_lag | actionable | -1 | -0.57 | 0.31 | 0.45 | 0.79 | 0.00 | no | no | 1.33e+07 | 65 | 0.08 |
| 7 | WATCH | PM | lead_lag | actionable | 1 | 0.57 | 0.31 | 0.89 | 0.95 | 0.03 | no | no | 9.08e+06 | 39 | 0.08 |
| 8 | WATCH | QCOM | lead_lag | actionable | -1 | -0.57 | 0.31 | 0.23 | 0.65 | 0.00 | no | no | 2.21e+07 | 52 | 0.08 |
| 9 | WATCH | MU | lead_lag | actionable | -1 | -0.57 | 0.31 | 0.14 | 0.60 | 0.00 | no | no | 2.58e+07 | 62 | 0.07 |
| 10 | WATCH | MO | lead_lag | actionable | 1 | 0.57 | 0.31 | 0.45 | 0.76 | 0.01 | no | no | 6.57e+06 | 65 | 0.07 |
| 11 | WATCH | CME | lead_lag | actionable | 1 | 0.57 | 0.31 | 0.23 | 0.65 | 0.00 | no | no | 9.89e+06 | 85 | 0.07 |
| 12 | WATCH | APH | lead_lag | actionable | -1 | -0.57 | 0.31 | 0.30 | 0.71 | 0.00 | no | no | 7.25e+06 | 67 | 0.07 |
| 13 | WATCH | AMAT | lead_lag | actionable | -1 | -0.57 | 0.31 | 0.19 | 0.63 | 0.00 | no | no | 1.49e+07 | 55 | 0.07 |
| 14 | WATCH | PG | lead_lag | actionable | 1 | 0.57 | 0.31 | 0.34 | 0.72 | 0.00 | no | no | 1.73e+07 | 31 | 0.07 |
| 15 | WATCH | LRCX | lead_lag | actionable | -1 | -0.57 | 0.31 | 0.17 | 0.61 | 0.00 | no | no | 1.22e+07 | 58 | 0.07 |
| 16 | WATCH | MCK | lead_lag | actionable | 1 | 0.57 | 0.31 | 0.23 | 0.66 | 0.00 | no | no | 7.98e+06 | 37 | 0.06 |
| 17 | WATCH | UNP | lead_lag | actionable | 1 | 0.57 | 0.31 | 0.13 | 0.58 | 0.00 | no | no | 1.51e+07 | 28 | 0.06 |
| 18 | WATCH | PFE | lead_lag | actionable | 1 | 0.57 | 0.31 | 0.03 | 0.52 | 0.00 | no | no | 1.7e+07 | 11 | 0.05 |
| 19 | WATCH | CB | lead_lag | actionable | 1 | 0.57 | 0.31 | 0.39 | 0.75 | 0.00 | no | no | 5.91e+06 | 14 | 0.05 |
| 20 | WATCH | WMT | lead_lag | watch | 0 | 0.00 | 0.31 | 1.44 | 1.00 | 0.22 | no | no | 1.79e+07 | 51 | 0.05 |

Why each ranks:

1. lead_lag on TXN: expected net edge 0.3 bps/day over 80 active OOS days (raw 14.0, shrunk 0.3, pattern mean -1.7), PSR 0.90, DSR 0.03, capacity 18.4m USD, signal -0.57 (short); WATCH: does not pass FDR, treat as unproven.
2. lead_lag on INTC: expected net edge 0.3 bps/day over 61 active OOS days (raw 21.1, shrunk 0.3, pattern mean -1.7), PSR 0.75, DSR 0.01, capacity 61.8m USD, signal -0.57 (short); WATCH: does not pass FDR, treat as unproven.
3. lead_lag on KLAC: expected net edge 0.3 bps/day over 70 active OOS days (raw 29.8, shrunk 0.3, pattern mean -1.7), PSR 0.92, DSR 0.01, capacity 7.8m USD, signal -0.57 (short); WATCH: does not pass FDR, treat as unproven.
4. lead_lag on ADI: expected net edge 0.3 bps/day over 77 active OOS days (raw 8.4, shrunk 0.3, pattern mean -1.7), PSR 0.80, DSR 0.01, capacity 10.9m USD, signal -0.57 (short); WATCH: does not pass FDR, treat as unproven.
5. lead_lag on NVDA: expected net edge 0.3 bps/day over 19 active OOS days (raw 31.6, shrunk 0.3, pattern mean -1.7), PSR 0.87, DSR 0.01, capacity 271.3m USD, signal -0.57 (short); WATCH: does not pass FDR, treat as unproven.
6. lead_lag on MRVL: expected net edge 0.3 bps/day over 65 active OOS days (raw 16.5, shrunk 0.3, pattern mean -1.7), PSR 0.79, DSR 0.00, capacity 13.3m USD, signal -0.57 (short); WATCH: does not pass FDR, treat as unproven.
7. lead_lag on PM: expected net edge 0.3 bps/day over 39 active OOS days (raw 18.1, shrunk 0.3, pattern mean -1.7), PSR 0.95, DSR 0.03, capacity 9.1m USD, signal +0.57 (long); WATCH: does not pass FDR, treat as unproven.
8. lead_lag on QCOM: expected net edge 0.3 bps/day over 52 active OOS days (raw 5.1, shrunk 0.3, pattern mean -1.7), PSR 0.65, DSR 0.00, capacity 22.1m USD, signal -0.57 (short); WATCH: does not pass FDR, treat as unproven.
9. lead_lag on MU: expected net edge 0.3 bps/day over 62 active OOS days (raw 7.7, shrunk 0.3, pattern mean -1.7), PSR 0.60, DSR 0.00, capacity 25.8m USD, signal -0.57 (short); WATCH: does not pass FDR, treat as unproven.
10. lead_lag on MO: expected net edge 0.3 bps/day over 65 active OOS days (raw 9.2, shrunk 0.3, pattern mean -1.7), PSR 0.76, DSR 0.01, capacity 6.6m USD, signal +0.57 (long); WATCH: does not pass FDR, treat as unproven.
11. lead_lag on CME: expected net edge 0.3 bps/day over 85 active OOS days (raw 3.2, shrunk 0.3, pattern mean -1.7), PSR 0.65, DSR 0.00, capacity 9.9m USD, signal +0.57 (long); WATCH: does not pass FDR, treat as unproven.
12. lead_lag on APH: expected net edge 0.3 bps/day over 67 active OOS days (raw 6.0, shrunk 0.3, pattern mean -1.7), PSR 0.71, DSR 0.00, capacity 7.3m USD, signal -0.57 (short); WATCH: does not pass FDR, treat as unproven.
13. lead_lag on AMAT: expected net edge 0.3 bps/day over 55 active OOS days (raw 5.8, shrunk 0.3, pattern mean -1.7), PSR 0.63, DSR 0.00, capacity 14.9m USD, signal -0.57 (short); WATCH: does not pass FDR, treat as unproven.
14. lead_lag on PG: expected net edge 0.3 bps/day over 31 active OOS days (raw 6.3, shrunk 0.3, pattern mean -1.7), PSR 0.72, DSR 0.00, capacity 17.3m USD, signal +0.57 (long); WATCH: does not pass FDR, treat as unproven.
15. lead_lag on LRCX: expected net edge 0.3 bps/day over 58 active OOS days (raw 6.9, shrunk 0.3, pattern mean -1.7), PSR 0.61, DSR 0.00, capacity 12.2m USD, signal -0.57 (short); WATCH: does not pass FDR, treat as unproven.
16. lead_lag on MCK: expected net edge 0.3 bps/day over 37 active OOS days (raw 5.3, shrunk 0.3, pattern mean -1.7), PSR 0.66, DSR 0.00, capacity 8.0m USD, signal +0.57 (long); WATCH: does not pass FDR, treat as unproven.
17. lead_lag on UNP: expected net edge 0.3 bps/day over 28 active OOS days (raw 4.5, shrunk 0.3, pattern mean -1.7), PSR 0.58, DSR 0.00, capacity 15.1m USD, signal +0.57 (long); WATCH: does not pass FDR, treat as unproven.
18. lead_lag on PFE: expected net edge 0.3 bps/day over 11 active OOS days (raw 0.8, shrunk 0.3, pattern mean -1.7), PSR 0.52, DSR 0.00, capacity 17.0m USD, signal +0.57 (long); WATCH: does not pass FDR, treat as unproven.
19. lead_lag on CB: expected net edge 0.3 bps/day over 14 active OOS days (raw 11.7, shrunk 0.3, pattern mean -1.7), PSR 0.75, DSR 0.00, capacity 5.9m USD, signal +0.57 (long); WATCH: does not pass FDR, treat as unproven.
20. lead_lag on WMT: expected net edge 0.3 bps/day over 51 active OOS days (raw 19.1, shrunk 0.3, pattern mean -1.7), PSR 1.00, DSR 0.22, capacity 17.9m USD, signal +0.00 (flat); WATCH: does not pass FDR, treat as unproven.

## Multiple testing

- Evaluated (pattern, key) pairs: 183. Benjamini-Hochberg passes (one pass over all pairs, one-sided Student t p-values, pairs with fewer than 30 active days have none): 0. Promoted (FDR pass and DSR >= 0.9): 0.
- Per-key Deflated Sharpe is deflated by 916 candidate trials, pattern books by 31 trials.
- Null-world calibration (same pipeline, simulator with zero planted edge; every promotion there is a false discovery, so the rate to compare with q is the share of runs with any promotion: 0.00 over 2 runs):

| seed | evaluated | fdr_pass | promoted | share | any_promoted |
| --- | --- | --- | --- | --- | --- |
| 1000 | 318 | 0 | 0 | 0.0000 | no |
| 1001 | 278 | 0 | 0 | 0.0000 | no |

## Self-adaptation replay

Controller state: `state/report_replay.json`; decision log: `state/report_replay.log.jsonl`; steps replayed: 749.

| strategy | state | since | days_in_state | trials | alarms | capital_multiplier | weight |
| --- | --- | --- | --- | --- | --- | --- | --- |
| dispersion | INCUBATE | 2023-12-27 | 749 | 1 | 0 | 0.000 | 0.000 |
| implied_corr_timing | INCUBATE | 2023-12-27 | 749 | 1 | 0 | 0.000 | 0.000 |
| lead_lag | INCUBATE | 2023-12-27 | 749 | 1 | 0 | 0.000 | 0.000 |
| residual_reversion | INCUBATE | 2023-12-27 | 749 | 1 | 0 | 0.000 | 0.000 |
| sparse_basket_arb | INCUBATE | 2023-12-27 | 749 | 1 | 0 | 0.000 | 0.000 |
| vrp_index_hedged | INCUBATE | 2023-12-27 | 749 | 1 | 0 | 0.000 | 0.000 |

Adaptive book vs equal weight (net, full history of the controller state). The adaptive book holds cash until a strategy earns promotion, so its return is lower by construction when few strategies are live. It is charged a reallocation cost on every weight change; equal weight never reallocates.

| book | n_obs | ann_return | ann_vol | sharpe | max_drawdown | psr | realloc_cost_ann |
| --- | --- | --- | --- | --- | --- | --- | --- |
| adaptive | 749 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.5000 | 0.0000 |
| equal_weight | 749 | -0.0126 | 0.0531 | -0.2373 | 0.1042 | 0.3368 | 0.0000 |

## What this report does not know

- Costs are a model (spread, square-root impact, borrow, financing, option vega spread), not fills.
- Option PnL is a constant-maturity variance proxy, not a replication with real strikes.
- PSR and DSR assume iid returns; serial correlation makes them optimistic.
- Capacity is a turnover over ADV heuristic and the option vega ADV defaults are rough guesses.
- Carry and quote-driven patterns (basis, ETF premium, skew) fill one session after the signal; a faster desk would see a different, possibly better, edge. Same-print fills are not simulated.
- Index weights are a static snapshot (today's weights on every historical row), so patterns that read them know future index membership and weight drift. Affected patterns are flagged data_lookahead and never ranked.
- Research and paper trading only. Not investment advice. Results on simulated data say nothing about live profitability; results on historical data are not a forecast.
