"""CLI: pulls each strategy's recent daily returns, computes rolling Sharpe
and pairwise correlation, allocates total_capital across them, prints the
result, and records it. Run weekly (cron / GitHub Actions schedule) --
this repo doesn't own a scheduler itself, see the README's "Not in scope".
"""
from __future__ import annotations

import argparse
from datetime import date, timedelta

import db
from allocation import allocate_capital, compute_correlation_matrix, rolling_sharpe


def run(lookback_days: int, sharpe_window: int, total_capital: float, min_weight_pct: float, max_weight_pct: float):
    returns_df = db.fetch_daily_returns(lookback_days)
    if returns_df.empty:
        raise SystemExit("No return data in the lookback window -- nothing to allocate against.")

    latest_sharpe = {}
    for strategy in returns_df.columns:
        sharpe_series = rolling_sharpe(returns_df[strategy].dropna(), sharpe_window)
        latest_sharpe[strategy] = float(sharpe_series.iloc[-1]) if not sharpe_series.dropna().empty else 0.0

    correlation_matrix = compute_correlation_matrix(returns_df)
    allocations = allocate_capital(latest_sharpe, correlation_matrix, total_capital, min_weight_pct, max_weight_pct)

    week_start = date.today() - timedelta(days=date.today().weekday())
    db.write_allocations(week_start, allocations, latest_sharpe)

    print(f"=== Strategy Capital Allocation: week of {week_start} ===")
    for strategy, capital_usd in sorted(allocations.items(), key=lambda kv: -kv[1]):
        pct = capital_usd / total_capital * 100
        print(f"  {strategy:<20} sharpe={latest_sharpe[strategy]:+.2f}  ${capital_usd:>10,.2f}  ({pct:.1f}%)")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--lookback-days", type=int, default=90)
    parser.add_argument("--sharpe-window", type=int, default=60)
    parser.add_argument("--total-capital", type=float, required=True)
    parser.add_argument("--min-weight-pct", type=float, default=0.0)
    parser.add_argument("--max-weight-pct", type=float, default=100.0)
    args = parser.parse_args()
    run(args.lookback_days, args.sharpe_window, args.total_capital, args.min_weight_pct, args.max_weight_pct)


if __name__ == "__main__":
    main()
