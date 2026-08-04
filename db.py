"""Owns its own schema -- no existing project in this portfolio produces a
per-strategy daily-return series, so unlike Project #33 (which reads tables
Projects #01/#31 already own), this repo defines `strategy_daily_returns`
itself. Not in scope: wiring in whichever process actually computes and
records each strategy's realized daily P&L -- that's a follow-on
integration (Project #25's strategy containers are the natural source,
since each already tracks its own `position_usd`).
"""
from __future__ import annotations

import os
from contextlib import contextmanager

import pandas as pd
import psycopg2
import psycopg2.extras

DATABASE_URL = os.getenv("DATABASE_URL")

RETURNS_SCHEMA = """
CREATE TABLE IF NOT EXISTS strategy_daily_returns (
    id            BIGSERIAL PRIMARY KEY,
    strategy      TEXT NOT NULL,
    trade_date    DATE NOT NULL,
    daily_return  NUMERIC NOT NULL,
    UNIQUE (strategy, trade_date)
);
"""

ALLOCATIONS_SCHEMA = """
CREATE TABLE IF NOT EXISTS strategy_allocations (
    id              BIGSERIAL PRIMARY KEY,
    strategy        TEXT NOT NULL,
    week_start_date DATE NOT NULL,
    capital_usd     NUMERIC NOT NULL,
    sharpe          NUMERIC,
    UNIQUE (strategy, week_start_date)
);
"""


@contextmanager
def _conn():
    conn = psycopg2.connect(DATABASE_URL)
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


def init_schema() -> None:
    with _conn() as conn, conn.cursor() as cur:
        cur.execute(RETURNS_SCHEMA)
        cur.execute(ALLOCATIONS_SCHEMA)


def fetch_daily_returns(lookback_days: int) -> pd.DataFrame:
    """Wide DataFrame: one column per strategy, one row per date, values are
    daily fractional returns. A strategy with no return recorded for a given
    date gets NaN there, not a dropped row -- pandas' own alignment on
    pivot handles that."""
    query = (
        "SELECT strategy, trade_date, daily_return FROM strategy_daily_returns "
        "WHERE trade_date >= CURRENT_DATE - %s::int ORDER BY trade_date"
    )
    with _conn() as conn:
        long_df = pd.read_sql(query, conn, params=(lookback_days,))

    if long_df.empty:
        return pd.DataFrame()

    wide = long_df.pivot(index="trade_date", columns="strategy", values="daily_return")
    return wide.astype(float)


def write_allocations(week_start_date, allocations: dict[str, float], sharpe_by_strategy: dict[str, float]) -> None:
    with _conn() as conn, conn.cursor() as cur:
        for strategy, capital_usd in allocations.items():
            cur.execute(
                "INSERT INTO strategy_allocations (strategy, week_start_date, capital_usd, sharpe) "
                "VALUES (%s, %s, %s, %s) "
                "ON CONFLICT (strategy, week_start_date) DO UPDATE SET capital_usd = EXCLUDED.capital_usd, sharpe = EXCLUDED.sharpe",
                (strategy, week_start_date, capital_usd, sharpe_by_strategy.get(strategy)),
            )
