from datetime import date, timedelta

import psycopg2
import pytest

import db


@pytest.fixture(autouse=True)
def _clean_tables():
    with psycopg2.connect(db.DATABASE_URL) as conn, conn.cursor() as cur:
        cur.execute(db.RETURNS_SCHEMA)
        cur.execute(db.ALLOCATIONS_SCHEMA)
        conn.commit()
        cur.execute("DELETE FROM strategy_daily_returns")
        cur.execute("DELETE FROM strategy_allocations")
        conn.commit()
    yield


def _insert_return(strategy, trade_date, daily_return):
    with psycopg2.connect(db.DATABASE_URL) as conn, conn.cursor() as cur:
        cur.execute(
            "INSERT INTO strategy_daily_returns (strategy, trade_date, daily_return) VALUES (%s, %s, %s)",
            (strategy, trade_date, daily_return),
        )
        conn.commit()


def test_fetch_daily_returns_pivots_wide_by_strategy():
    today = date.today()
    _insert_return("momentum", today - timedelta(days=2), 0.01)
    _insert_return("mean_reversion", today - timedelta(days=2), -0.005)
    _insert_return("momentum", today - timedelta(days=1), 0.02)

    df = db.fetch_daily_returns(lookback_days=30)
    assert set(df.columns) == {"momentum", "mean_reversion"}
    assert df.shape[0] == 2


def test_fetch_daily_returns_respects_lookback_window():
    today = date.today()
    _insert_return("momentum", today - timedelta(days=100), 0.05)
    _insert_return("momentum", today - timedelta(days=1), 0.01)

    df = db.fetch_daily_returns(lookback_days=30)
    assert df["momentum"].dropna().tolist() == [0.01]


def test_fetch_daily_returns_empty_when_no_rows():
    df = db.fetch_daily_returns(lookback_days=30)
    assert df.empty


def test_write_allocations_upserts_on_conflict():
    week_start = date.today()
    db.write_allocations(week_start, {"momentum": 6000.0}, {"momentum": 1.2})
    db.write_allocations(week_start, {"momentum": 7000.0}, {"momentum": 1.5})

    with psycopg2.connect(db.DATABASE_URL) as conn, conn.cursor() as cur:
        cur.execute("SELECT capital_usd, sharpe FROM strategy_allocations WHERE strategy = 'momentum'")
        rows = cur.fetchall()
    assert len(rows) == 1
    assert float(rows[0][0]) == 7000.0
    assert float(rows[0][1]) == 1.5
