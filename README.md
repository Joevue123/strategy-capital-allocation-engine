# Strategy Capital Allocation Engine

Running multiple strategies with fixed, hand-picked capital splits ignores
which ones are actually earning their allocation right now. This computes
each strategy's rolling Sharpe ratio from its recent daily returns, weighs
strategies that are currently correlated with the rest of the book slightly
less (diversification is worth something, not everything), and produces a
new capital split -- meant to run weekly.

Owns its own schema (`strategy_daily_returns`, `strategy_allocations`) --
unlike Project #33 (which reads tables Projects #01/#31 already own), no
existing project in this portfolio produces a per-strategy daily-return
series yet. **Not in scope:** wiring in whichever process actually computes
and records each strategy's realized daily P&L, and actually moving capital
based on the result -- this repo computes and records the recommended split;
Project #25's strategy containers (each already tracking its own
`position_usd`) are the natural source for the missing write side. Also not
in scope: a scheduler -- run `allocate.py` from cron, a GitHub Actions
schedule, or by hand; this repo is the allocation logic, not the thing that
triggers it weekly.

## Setup

```bash
cp .env.example .env   # fill in DATABASE_URL
pip install -r requirements-dev.txt
```

## Usage

```bash
docker build -t strategy-capital-allocation-engine .

docker run --rm --network spx-scanner_default --env-file .env \
  strategy-capital-allocation-engine --total-capital 100000 --max-weight-pct 60
```

```
=== Strategy Capital Allocation: week of 2026-08-03 ===
  momentum             sharpe=+1.85  $ 60,000.00  (60.0%)
  mean_reversion        sharpe=+0.42  $ 40,000.00  (40.0%)
```

`--lookback-days` (default 90) bounds how much return history is pulled;
`--sharpe-window` (default 60) is the trailing window each rolling Sharpe is
computed over; `--min-weight-pct` / `--max-weight-pct` (default 0/100) cap
each strategy's share of `--total-capital`, with any capped-off amount
redistributed proportionally to the strategies still under their cap.

## How it works

1. **`allocation.py`** -- pure logic, no I/O.
   - `rolling_sharpe()` -- annualized Sharpe over a trailing window; `NaN`
     wherever the window isn't full yet or its std is exactly zero (an
     undefined Sharpe, not an infinite one).
   - `compute_correlation_matrix()` / `average_correlation()` -- pairwise
     Pearson correlation of daily returns across strategies, and one
     strategy's average correlation with every other strategy.
   - `allocate_capital()` -- floors each strategy's weight at its Sharpe (a
     non-positive Sharpe gets `0`; if *every* strategy is non-positive, the
     book falls back to an equal split rather than allocating nothing),
     discounts each surviving weight by its average correlation with the
     rest of the book (a maximally-correlated strategy still keeps at least
     30% of its Sharpe-based weight -- correlation discounts, it doesn't
     disqualify), normalizes to 100%, then `_apply_caps()` iteratively
     clamps every weight into `[min_weight_pct, max_weight_pct]` and
     redistributes the capped-off excess/shortfall proportionally across
     whichever strategies aren't pinned to a bound yet. Raises `ValueError`
     up front if the requested min/max caps are mathematically infeasible
     for the number of strategies involved (e.g. a 60% floor with only two
     strategies).
2. **`db.py`** -- `fetch_daily_returns()` pivots the long
   `strategy_daily_returns` table into the wide DataFrame
   `allocation.py` needs; `write_allocations()` upserts each week's result
   into `strategy_allocations` for audit.
3. **`allocate.py`** -- the CLI: fetches returns, computes each strategy's
   latest rolling Sharpe, computes the correlation matrix, calls
   `allocate_capital()`, writes the result, and prints the table above.

## Tests

```bash
pytest tests/ -v
```

- `test_allocation.py` -- pure logic, no DB: `rolling_sharpe()`'s
  window-not-full and zero-std `NaN` cases; correlation matrix symmetry and
  self-exclusion; `_normalize()`'s equal-split fallback on an all-zero
  input; `_apply_caps()` respecting both a max (redistributing excess down)
  and a min (pulling shortfall from others) cap; `allocate_capital()`
  giving more to higher Sharpe, zeroing a negative-Sharpe strategy,
  falling back to equal split when every strategy is non-positive,
  discounting a highly-correlated strategy relative to an uncorrelated one
  with identical Sharpe, and raising on an infeasible min/max cap.
- `test_db.py` -- written against a real `DATABASE_URL`, same convention as
  Project #33: pivot correctness, lookback-window filtering, empty-result
  handling, and `write_allocations()`'s upsert-on-conflict behavior. This
  sandbox's local Postgres has no working credentials (checked, same
  limitation documented in earlier projects), so these are written to the
  same standalone-schema convention as `test_db.py` elsewhere in this
  portfolio but not run here -- only the pure-logic tests above are
  actually verified.

## Notes

- `_apply_caps()`'s redistribution is iterative rather than a single pass:
  capping one strategy at its max can push another over the (now smaller)
  remaining budget, so it repeats clamp-and-redistribute until nothing
  moves or every strategy has hit a bound.
- The diversification penalty uses each strategy's average correlation with
  *every other strategy in the matrix*, not just the ones that ended up
  with nonzero weight -- a strategy that's currently zeroed out by a
  non-positive Sharpe still counts toward its neighbors' correlation
  penalty, since it could earn an allocation again next week and the
  correlation relationship doesn't change week to week.
