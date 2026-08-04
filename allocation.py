"""Pure allocation logic, no I/O. Combines each strategy's rolling Sharpe
ratio (how well it's earning its capital right now) with a diversification
penalty (how correlated it is with the rest of the currently-eligible book)
into a capital weight, then enforces per-strategy min/max caps by
redistributing capped-off excess to whichever strategies still have room.
"""
from __future__ import annotations

# A maximally-correlated strategy still keeps at least 30% of its
# Sharpe-based weight -- correlation discounts a strategy's allocation, it
# doesn't disqualify it outright the way a non-positive Sharpe does.
MIN_CORRELATION_PENALTY = 0.3


def rolling_sharpe(returns, window: int, periods_per_year: int = 252):
    """returns: a pandas Series of daily fractional returns. Annualized
    Sharpe over a trailing window. NaN wherever fewer than `window` samples
    exist yet or the window's std is exactly zero (an undefined Sharpe, not
    an infinite one)."""
    roll_mean = returns.rolling(window).mean()
    roll_std = returns.rolling(window).std()
    sharpe = (roll_mean / roll_std) * (periods_per_year**0.5)
    return sharpe.where(roll_std > 0)


def compute_correlation_matrix(returns_df):
    """returns_df: wide DataFrame, one column per strategy, one row per
    date, values are daily fractional returns. Pairwise Pearson correlation
    using whatever dates each pair of strategies has in common."""
    return returns_df.corr(min_periods=1)


def average_correlation(strategy: str, correlation_matrix) -> float | None:
    """Average pairwise correlation of `strategy` with every OTHER strategy
    in the matrix. None if it's the only strategy in the matrix (nothing to
    correlate against)."""
    others = [s for s in correlation_matrix.columns if s != strategy]
    if not others:
        return None
    return float(correlation_matrix.loc[strategy, others].mean())


def allocate_capital(
    latest_sharpe: dict[str, float],
    correlation_matrix,
    total_capital: float,
    min_weight_pct: float = 0.0,
    max_weight_pct: float = 100.0,
) -> dict[str, float]:
    n = len(latest_sharpe)
    if n and min_weight_pct * n > 100 + 1e-9:
        raise ValueError("min_weight_pct * number of strategies exceeds 100% -- infeasible")
    if n and max_weight_pct * n < 100 - 1e-9:
        raise ValueError("max_weight_pct * number of strategies is below 100% -- infeasible")

    # Negative or zero Sharpe means this cycle's capital shouldn't chase
    # that strategy at all -- floor it to zero rather than letting a
    # negative Sharpe subtract from the book.
    base_weight = {s: max(sharpe, 0.0) for s, sharpe in latest_sharpe.items()}

    if sum(base_weight.values()) == 0:
        # No strategy currently shows positive risk-adjusted edge -- fall
        # back to an equal split rather than allocating nothing at all.
        base_weight = {s: 1.0 for s in latest_sharpe}

    penalized_weight = {}
    for s, w in base_weight.items():
        if w == 0:
            penalized_weight[s] = 0.0
            continue
        avg_corr = average_correlation(s, correlation_matrix)
        penalty = 1.0 if avg_corr is None else max(1.0 - max(avg_corr, 0.0), MIN_CORRELATION_PENALTY)
        penalized_weight[s] = w * penalty

    weights = _normalize(penalized_weight)
    weights = _apply_caps(weights, min_weight_pct / 100, max_weight_pct / 100)

    return {s: w * total_capital for s, w in weights.items()}


def _normalize(weights: dict[str, float]) -> dict[str, float]:
    total = sum(weights.values())
    if total == 0:
        n = len(weights)
        return {s: 1.0 / n for s in weights} if n else {}
    return {s: w / total for s, w in weights.items()}


def _apply_caps(weights: dict[str, float], min_weight: float, max_weight: float) -> dict[str, float]:
    """Iteratively clamps each weight into [min_weight, max_weight] and
    redistributes the capped-off excess/shortfall proportionally across
    whichever strategies aren't pinned to a bound yet, repeating until
    nothing moves or every strategy has hit a bound."""
    weights = dict(weights)
    pinned: set[str] = set()

    for _ in range(len(weights) + 1):
        changed = False
        for s in [s for s in weights if s not in pinned]:
            if weights[s] > max_weight:
                weights[s] = max_weight
                pinned.add(s)
                changed = True
            elif weights[s] < min_weight:
                weights[s] = min_weight
                pinned.add(s)
                changed = True

        remaining = 1.0 - sum(weights.values())
        free = [s for s in weights if s not in pinned]
        free_total = sum(weights[s] for s in free)
        if free and free_total > 0:
            for s in free:
                weights[s] += remaining * (weights[s] / free_total)
        elif free:
            for s in free:
                weights[s] += remaining / len(free)

        if not changed:
            break

    return weights
