# Index-Arb Lab

A research and paper-trading lab for relative-value trades between four linked layers: a single stock, its
listed options, the index futures on an index that contains it, and the ETFs that hold it.

**Research and paper trading only. Not investment advice. Simulated results say nothing about live
profitability, and nothing here is a profit claim.** The lab is skeptical by design: an edge is treated as
false until it survives modeled costs, an out-of-sample walk-forward and multiple-testing correction.

The brief the lab was built against is in `PROMPT.md`. Market context for the patterns is in
`docs/market_context.md`.

## Install

Python 3.11 or later with numpy, pandas and scipy. No other dependencies.

```
cd index-arb-lab
pip install -e .[dev]      # or run in place with PYTHONPATH=.
python -m pytest -q
```

## Commands

```
python -m arblab simulate [--seed 0] [--days 1500] [--stocks 60] [--null] [--out data/sim.pkl]
python -m arblab scan     [--source synthetic|live|file] [--top 20] [--no-fill] [--out candidates.json|.md]
python -m arblab backtest [--pattern NAME] [--out scorecard.csv]
python -m arblab adapt    [--reset]
python -m arblab collect  --tickers AAPL,MSFT,SPX [--dir data/snapshots]
python -m arblab report   [--null-seeds 2] [--out reports/report.md]
```

- `simulate` writes a simulated market (planted edges, or `--null` for a world with none) as a pickle that
  the other commands read with `--source file --market PATH`.
- `scan` runs the full pipeline and prints the next `--top` (20) ranked candidates with a one-sentence
  reason each. Every row carries an explicit tier, and the counts per tier are printed:
  `PROMOTED` (passes the FDR step and the Deflated Sharpe gate, positive expected net edge), `WATCH`
  (positive expected net edge, gates not passed: unproven) and `BELOW_COST` (expected net edge not
  positive: listed only to fill the table, not tradable). Order: tier first, then score. Nothing is
  promoted unless it passes the gates; filling the table never changes a tier. `--no-fill` lists only
  the pairs with a positive net expectancy, however few.
- `backtest` prints the walk-forward scorecard per pattern (gross and net Sharpe, PSR, DSR, PBO, capacity).
- `adapt` replays the self-adaptation loop over the per-pattern out-of-sample net returns, writes the
  controller state to `state/controller.json` and a decision log next to it, and prints the lifecycle table
  and adaptive versus equal-weight performance. Run again and it resumes from the saved state.
- `collect` snapshots option metrics (30d ATM vol, 25 delta skew, implied forward gap, straddle width) from
  free delayed chains into an append-only daily store, so option history accrues over time.
- `report` writes a self-contained markdown report including a null-world false-discovery calibration.

Shared options: `--train 504 --test 63` (walk-forward window, sessions), `--capital 1e6` (USD per key, used
by the impact model), `--state-dir state` (trial ledger and controller state), `--no-ledger`. With
`--source live`: `--refresh` (rebuild the saved panels from the network), `--live-dir DIR`.

## Architecture

| Module | Role |
|---|---|
| `arblab/types.py` | Contracts: `MarketData`, `PatternOutput`, `Candidate` |
| `arblab/data/synthetic.py` | Market simulator with 10 switchable planted edges and a null world |
| `arblab/data/adapters.py`, `snapshots.py` | Free-data adapters (Yahoo, Cboe, SSGA) and the option snapshot store |
| `arblab/data/live.py` | The two live panels (equity, vol) built from free daily data, saved for offline use |
| `arblab/pricing/` | Black-Scholes, parity and implied borrow, implied and realized correlation, futures carry |
| `arblab/patterns/` | 12 trade structures, one module each, auto-registered |
| `arblab/costs.py` | Spread, square-root impact, borrow, financing, option vega spread; recalibration from fills |
| `arblab/backtest.py` | Single run, walk-forward, trial ledger, truncation-invariance check |
| `arblab/metrics.py` | Sharpe, PSR, Deflated Sharpe, PBO (CSCV), alpha half-life, shrinkage, Benjamini-Hochberg |
| `arblab/pipeline.py` | `run_research` (everything above, per pattern and per key) and `run_adapt` |
| `arblab/scan.py` | `scan`: ranks (key, pattern) pairs into the candidate list |
| `arblab/adapt/` | Regime detector, bandit allocator, drift detectors, lifecycle gates, controller |
| `arblab/report.py`, `cli.py` | Markdown report and the command line |

Patterns: cash_futures_basis, etf_nav_premium, sparse_basket_arb, index_rebalance, residual_reversion,
lead_lag, dispersion, implied_corr_timing, vrp_index_hedged, parity_borrow, earnings_vol_rv, skew_rv.

## Timing convention

Everything stored at row t is known at the close of day t. A position decided at close t earns the return
from t to t+1, never earlier. `arblab.utils.held()` and `traded()` implement the alignment. Every pattern is
checked by rerunning it on data cut at random dates: outputs on the surviving rows must match the full run
exactly, so lookahead cannot pass. The pipeline itself is tested the same way.

Three things the truncation check cannot see are handled explicitly:

- **Book weights.** A pattern book gives equal capital to every key that carried a position into day t.
  Keys that only enter at close t are charged their entry cost at the weight they will have tomorrow and
  never dilute the return already earned that day (`backtest.book_weights`).
- **Same-print fills.** cash_futures_basis, etf_nav_premium and skew_rv build their signal from the very
  quote they would fill at, so iid quote noise would be both trigger and fill. They execute one session
  after the decision (`exec_lag = 1`); `exec_lag = 0` is kept as a diagnostic only.
- **Data that is not point-in-time.** Real-data panels carry today's index weights on every row
  (`meta['weights_static']`). Patterns that read the weights (sparse_basket_arb, dispersion,
  implied_corr_timing) are flagged `data_lookahead` on such a panel and the scan refuses their candidates.

## How a run is measured

1. Truncation check per pattern, plus the data-lookahead flag above.
2. Walk-forward: every parameter set in the pattern's grid is a trial and is recorded in a persistent trial
   ledger. A trial is (pattern, parameters, context), where the context fingerprints the walk-forward
   settings, the objective, the capital, the cost model and the data set: re-tuning any of them adds a full
   grid of trials, while rerunning the same thing (or the same panel with more sessions appended) adds none.
   For each test window the config is chosen on the preceding train window only. When the chosen config
   changes between folds, the old book is liquidated and the new one established, and that cost is charged.
3. Costs are applied per leg; all reported numbers are net unless labeled gross. Cash legs are booked as
   funded excess returns (cash return minus rate times dt), so the benchmark rate is counted once, in gross;
   the cost model adds the financing spread on the notional actually held, the borrow fee on short stock
   and short ETF, and the option spread by underlying (index options and single-name options have their
   own half spread and vega ADV, whatever key a pattern reports under).
4. Universe gate: within each fold a key is traded in the test window only if its train-window net edge,
   shrunk toward the pattern mean (empirical Bayes, precision-weighted between-key variance), is at least
   one posterior standard deviation above zero. Keys with no evidence of their own inherit the
   pattern-level prior. Keys that enter or leave the gate while holding a position pay for the trade. The
   scorecard shows both the gated book (`oos_sharpe`) and the ungated one (`oos_sharpe_raw`).
5. Per pattern and per key: net Sharpe, Probabilistic Sharpe, Deflated Sharpe, PBO across the grid,
   drawdown, alpha half-life, capacity. A pattern book is deflated by the cumulative number of trials; a
   key is deflated by the cumulative number of candidate trials (configs times keys evaluated), because the
   scan surfaces the best of all pairs. The hurdle uses the sampling variance of a zero-edge Sharpe,
   1 / (n - 1); the ledger's cross-trial variance is a diagnostic only.
6. Scan: score = shrunk expected net bps per active day x confidence (key PSR blended with pattern PSR by
   sample size) x log-capacity factor x current-signal factor, and zero unless the key's own mean is
   positive. One Benjamini-Hochberg pass at q = 0.10 across all evaluated pairs (all panels of a live
   run), on one-sided Student t p-values; a pair with fewer than 30 active days has no p-value and cannot
   pass. Tiers: `PROMOTED` = FDR pass and DSR >= 0.90 and positive expected net edge; `WATCH` = positive
   expected net edge only; `BELOW_COST` = the rest, shown only to fill the table. The `status` column
   (`actionable` or `watch`) only says whether a position is on today. Caps: 5 per pattern, 2 per ticker
   (index-level trades are exempt from the ticker cap); when the table is filled the caps are relaxed
   first for further positive pairs, then for BELOW_COST ones.

## The self-adaptation loop

`AdaptiveController.step()` runs once per day on the net returns of each strategy:

1. Regime: a causal stress score (index vol, implied vol, correlation) labels the day calm, normal, stressed
   or crisis; per-regime performance scales each strategy's capital.
2. Reality gap: realized versus modeled costs feed a ratio that the cost model can consume
   (`CostModel.recalibrate`) and that blocks promotion when costs run above the model.
3. Drift: Page-Hinkley, CUSUM, a Sharpe-decay monitor and a drawdown guard run against the reference
   distribution. When the reference is the strategy's own pre-live sample it is treated as an estimate:
   the mean is lowered by one standard error and the Sharpe monitor is told the sample size. An alarm cuts
   capital (probation) before drawdown does; a second NEW alarm retires the strategy. The drawdown guard is
   re-armed on entry to probation, so the breach that caused the probation cannot retire the strategy the
   next day: only a drawdown that deepens by a further 25% does.
4. Lifecycle: INCUBATE to PAPER needs a Deflated Sharpe probability of 0.90 on at least 250 observations
   and PBO at or below 0.35. The gate is evaluated every 21 observations and deflates by the research trial
   count (the ledger total) plus the number of looks already taken. PAPER to LIVE needs 40 clean paper
   days; RETIRED strategies can re-enter after a cooldown as a new trial, with a fresh drift reference.
5. Allocation: a Thompson-sampling (or Hedge) bandit splits capital across live strategies on standardized
   net returns. An arm whose posterior mean does not beat cash gets nothing and the invested total is scaled
   by the probability that the best arm beats cash, so a book of losing arms goes to cash. Per-strategy and
   per-family caps are enforced on the final weights, after the regime multiplier. Unallocated capital
   stays in cash.

Every change is written to a JSON-lines decision log with its reason. In `python -m arblab adapt` the only
backtest evidence handed to the controller is the pre-sample PBO and the research trial count, so promotion
rests on the Deflated Sharpe the controller computes from returns it has observed itself. The adaptive book
is charged for every change of weights (cost per unit of capital moved, per pattern book), and its daily
returns are appended to `state/controller.returns.csv`, so a resumed run reports the same history as one
long replay.

## Plugging in real data

- `python -m arblab scan --source live` (also `backtest`, `adapt`, `report`) uses the two panels built by
  `python -m arblab.data.live` from free daily data and saved under `data/live/` (they load offline;
  `--refresh` rebuilds them and needs network access to Yahoo, SSGA and GitHub):
  - `equity`: about 100 large SPX names, SPY holdings as weights, VIX as index implied vol, the 13-week
    bill as the rate, and a SYNTHETIC future at fair carry (the free ES=F bar closes later than the cash
    index). Runs residual_reversion, lead_lag and sparse_basket_arb.
  - `vol`: the names with a listed Cboe single-stock volatility index (5 today), used as 30 day implied
    vol. Runs dispersion, implied_corr_timing and vrp_index_hedged.

  Each panel runs only what it can measure. cash_futures_basis and etf_nav_premium are unmeasurable on
  free daily data (they need synchronized intraday quotes and a NAV history); index_rebalance,
  parity_borrow, earnings_vol_rv and skew_rv lack their inputs. The scan prints every skip with its reason.
  Both panels share one trial ledger, the candidate tables are merged, every Deflated Sharpe is recomputed
  against the final cumulative counts and ONE Benjamini-Hochberg pass covers the merged table. Because the
  weights are a static snapshot, the three weight-reading patterns are scored in the scorecard but their
  candidates are refused.
- `--source live --tickers AAPL,MSFT,NVDA` (or `--index NDX`, or `--snapshots DIR`) uses the older
  single-panel adapter (`arblab.data.adapters.build_market_data`) with the real continuous future.
- Free data has no option history. Schedule `python -m arblab collect` daily; once snapshots overlap the
  price panel, pass `--snapshots DIR` and the option patterns become available. Until then they are
  skipped and listed as such.
- For your own data, fill a `MarketData` (see `arblab/types.py`; `md.validate()` checks alignment) and
  call `run_research(md)` then `scan(result, md)`. Optional fields left as `None` switch off the patterns
  that need them. Set `meta['weights_static'] = True` if the index weights are not point-in-time, and
  `meta['etf_price_adjusted'] = True` if the ETF series is dividend adjusted.
- Paper or live fills go back in through `CostModel.recalibrate(fills)` and the controller's `costs`
  context.

## Known limits

Read these before trusting any number. The figures below were measured after the adversarial review fixes
(tests in `tests/test_review_fixes.py`); several are worse than before the review, on purpose.

**Simulator edges versus costs.** At the simulator's default sizes, seven of the ten planted edges do not
clear the cost model at 1e6 USD per key, and the lab correctly does not promote them. Measured on seed 0
with an oracle universe (planted tickers only): residual_ou earns about 2 bps per active day gross against
4 to 5 bps of cost; lead_lag is about 12 bps on a one sigma day against a 20 bps round trip and cannot be
identified by a 120 day regression; vrp (3 vol points) is about 8 bps per day gross against 10 bps of
option spread and roll; borrow_gap (1% annualized) is 8 bps of price against a round trip above 100 bps;
earnings_rich (1.2x) is about 2 vol points per event against about 1.3 points of spread plus roll (its
gated book is positive on seed 0 only, by luck of the gate, and flat or negative on seeds 1 to 3); skew_mr
(1.2 vol points) reverts by less than the 3.2 point wing round trip; corr_premium (8 correlation points)
earns about 10 bps per active day gross in implied_corr_timing against about 10 bps of cost once its
single-name basket pays the single-name option spread. The corresponding acceptance checks are marked
xfail. `tests/test_integration.py` also runs a cost-clearing world (sizes listed there) in which nine of
ten pattern books have a positive net Sharpe and 10 pairs are promoted, all on planted tickers. skew_rv is
not recovered: its config is chosen on a book where 50 noise names lose the wing spread, and the gate then
shrinks the 10 good names to the negative pattern mean.

**Nothing is promoted at default sizes.** On seeds 0 to 3 the scan promotes no pair (per-key Deflated
Sharpe is now deflated by about 1,400 to 1,600 candidate trials, not by 61) and lists 12, 20, 13 and 15
pairs with a positive expectancy as WATCH; 5, 5, 6 and 4 of the 10 edges reach the top 20. At pattern level
only cash_futures_basis on seed 0 clears the Deflated Sharpe gate (0.93, net Sharpe 1.9 after the
one-session execution lag, 2.4 before it). The adapt replay promotes nothing in that world either: the
basis book's pre-sample PBO is 0.44 against a gate of 0.35. Do not read a single seed as a guarantee.

**Null world.** After the execution lag the simulator's quote noise is no longer tradable: on null seeds 0
to 5 no pattern has a material gross Sharpe (largest absolute value 1.6), no pair passes the FDR step and
nothing is promoted; 0 to 8 pairs per run sit in WATCH on noise alone, which is what WATCH means. The
calibration tests show P(any FDR pass) and P(any promotion) at or below q = 0.10 under a global null with
normal and t(3) returns. With `exec_lag = 0` the old leak is still visible (gross Sharpe 3.6, 4.8 and 30
for basis, ETF premium and skew): that switch is a diagnostic, never a strategy.

**Execution lag is a modeling choice.** One full session between decision and fill is conservative for a
desk that can trade the close it observes. Together with the funding and ETF borrow corrections it took
the basis book's net Sharpe from 2.4 to 1.9 and the ETF premium book's from 1.6 to 1.5 on seed 0. Intraday
data would be needed to do better than "same print" or "next close".

**Costs are a model.** Square-root impact with k = 0.5 puts a 1e6 USD order in a 60m ADV stock at about 13
bps one way; that is what kills the single-stock patterns. Financing and futures roll cost use the exact
holdings each pattern reports; a pattern from outside the library that reports none falls back to a
cumulative-turnover proxy that overstates them. Option vega ADV defaults behind `capacity_usd` are rough
guesses; implied_corr_timing capacity is bound by its largest single-name leg (about 0.3m USD in the
simulator). A config switch at a fold boundary is charged as a full liquidation plus a full establishment,
which overstates the cost when the two books overlap. The reallocation cost of the adapt loop is a coarse
per-book rate.

**No cost-aware entry bands yet.** Patterns enter on fixed z-scores, so they trade noise names whose
expected move is below the round-trip cost. The universe gate removes most of that drag after the fact; a
band solved from the cost model inside each pattern would be the better fix.

**Option PnL is a proxy.** Variance PnL uses a constant-maturity variance swap approximation rolled daily;
skew and parity PnL are mark-to-market proxies. None is a replication with real strikes and Greeks. The
parity synthetic is costed as two ATM options at the single-name option spread.

**Statistics.** PSR and DSR assume iid returns; serial correlation makes them optimistic. The FDR step uses
a Student t p-value, which is close to nominal for symmetric fat tails but still mildly optimistic for
strongly negative skew (short volatility). Candidate trials count configs times keys as if independent,
which is conservative. Trial identity ignores the end date of a panel, so extending a sample is free while
changing its start, universe, costs or walk-forward settings is not. PBO is close to 0.5 by construction
when the configs in a grid are near equivalent, which can block a genuine edge at the INCUBATE gate. The
universe gate assumes a normal prior across keys and is conservative when only a few keys carry an edge.

**Live data.** Weights are today's weights held constant back in time (survivorship and drift lookahead),
so sparse_basket_arb, dispersion and implied_corr_timing are flagged and never ranked on live panels; the
universe itself is survivorship selected, which the flag does not cure for the other patterns. The future
is synthetic (hedging with it equals hedging with the cash index at fair carry: real hedges are noisier),
the ETF NAV equals the ETF price, the dividend yield is a constant, and the vol panel has five names, whose
volatility indices are not tradable instruments. Borrow fees, earnings dates and index events are not
supplied by the free sources. On the saved panels (as of 2026-12-21) nothing is promoted and nothing passes
the FDR step. The legacy `--tickers` path still has asynchronous closes (cash 16:00, futures later) and a
continuous future that rolls on a different schedule than the modeled expiry.

**Adapt loop.** The replay consumes pattern-level out-of-sample books from one walk-forward. It starts in
cash and needs about 290 sessions before anything can go live, so the adaptive book is not comparable to
equal weight on return, only on risk-adjusted terms; equal weight also pays no reallocation cost. Drift
detection is slow by design: measured on Gaussian paths with a true daily Sharpe of 0.1 and a reference
estimated from 290 own returns, 16% of 1500 day stationary paths raise at least one alarm (36% before the
reference correction, 22% with a perfectly known reference); an edge that vanishes is caught within 1200
days on 60% of paths (median 657 days), a sign flip on 98% (median 251 days) and a half sigma drop always
(median 51 days). The bandit cannot tell a slightly negative arm from zero: with five arms at a daily
Sharpe of -0.10 it ends in cash, at -0.03 it still holds about a quarter of capital on average.
