import pandas as pd
import pytest

from allocation import (
    _apply_caps,
    _normalize,
    allocate_capital,
    average_correlation,
    compute_correlation_matrix,
    rolling_sharpe,
)


def test_rolling_sharpe_nan_before_window_is_full():
    returns = pd.Series([0.01, 0.02, -0.01, 0.005, 0.015])
    sharpe = rolling_sharpe(returns, window=5)
    assert sharpe.iloc[:4].isna().all()
    assert not pd.isna(sharpe.iloc[4])


def test_rolling_sharpe_nan_when_std_is_zero():
    returns = pd.Series([0.01, 0.01, 0.01, 0.01])
    sharpe = rolling_sharpe(returns, window=4)
    assert pd.isna(sharpe.iloc[-1])


def test_rolling_sharpe_positive_for_consistently_positive_returns():
    returns = pd.Series([0.01, 0.012, 0.009, 0.011, 0.013])
    sharpe = rolling_sharpe(returns, window=5)
    assert sharpe.iloc[-1] > 0


def test_compute_correlation_matrix_is_symmetric_with_unit_diagonal():
    df = pd.DataFrame({"a": [0.01, 0.02, -0.01, 0.03], "b": [0.02, 0.01, -0.02, 0.01]})
    corr = compute_correlation_matrix(df)
    assert corr.loc["a", "a"] == pytest.approx(1.0)
    assert corr.loc["a", "b"] == pytest.approx(corr.loc["b", "a"])


def test_average_correlation_none_when_only_one_strategy():
    df = pd.DataFrame({"a": [0.01, 0.02, -0.01]})
    corr = compute_correlation_matrix(df)
    assert average_correlation("a", corr) is None


def test_average_correlation_excludes_self():
    df = pd.DataFrame({"a": [1.0, 1.0, 1.0], "b": [1.0, 1.0, 1.0], "c": [-1.0, -1.0, -1.0]})
    corr = compute_correlation_matrix(df)
    # a vs a would be 1.0 -- excluding self should pull the average away from that
    assert average_correlation("a", corr) != pytest.approx(1.0)


def test_normalize_sums_to_one():
    weights = _normalize({"a": 3.0, "b": 1.0})
    assert weights["a"] == pytest.approx(0.75)
    assert weights["b"] == pytest.approx(0.25)


def test_normalize_falls_back_to_equal_split_when_all_zero():
    weights = _normalize({"a": 0.0, "b": 0.0})
    assert weights == {"a": 0.5, "b": 0.5}


def test_apply_caps_respects_max_and_redistributes_excess():
    weights = _apply_caps({"a": 0.9, "b": 0.1}, min_weight=0.0, max_weight=0.5)
    assert weights["a"] == pytest.approx(0.5)
    assert weights["b"] == pytest.approx(0.5)


def test_apply_caps_respects_min_and_pulls_from_others():
    weights = _apply_caps({"a": 0.98, "b": 0.02}, min_weight=0.2, max_weight=1.0)
    assert weights["b"] == pytest.approx(0.2)
    assert weights["a"] == pytest.approx(0.8)


def test_allocate_capital_gives_more_to_higher_sharpe():
    corr = pd.DataFrame({"a": [1.0, 0.0], "b": [0.0, 1.0]}, index=["a", "b"])
    result = allocate_capital({"a": 2.0, "b": 0.5}, corr, total_capital=10_000)
    assert result["a"] > result["b"]
    assert result["a"] + result["b"] == pytest.approx(10_000)


def test_allocate_capital_zeroes_out_negative_sharpe_strategy():
    corr = pd.DataFrame({"a": [1.0, 0.0], "b": [0.0, 1.0]}, index=["a", "b"])
    result = allocate_capital({"a": 1.5, "b": -0.5}, corr, total_capital=10_000)
    assert result["b"] == 0.0
    assert result["a"] == pytest.approx(10_000)


def test_allocate_capital_falls_back_to_equal_split_when_all_sharpe_non_positive():
    corr = pd.DataFrame({"a": [1.0, 0.0], "b": [0.0, 1.0]}, index=["a", "b"])
    result = allocate_capital({"a": -1.0, "b": -0.5}, corr, total_capital=10_000)
    assert result["a"] == pytest.approx(5_000)
    assert result["b"] == pytest.approx(5_000)


def test_allocate_capital_discounts_highly_correlated_strategy():
    # a and b have identical Sharpe, but a is highly correlated with c
    # (which also gets capital) while b is uncorrelated -- b should end up
    # with more capital than a despite the equal starting Sharpe.
    corr = pd.DataFrame(
        {"a": [1.0, 0.0, 0.95], "b": [0.0, 1.0, 0.0], "c": [0.95, 0.0, 1.0]},
        index=["a", "b", "c"],
    )
    result = allocate_capital({"a": 1.0, "b": 1.0, "c": 1.0}, corr, total_capital=30_000)
    assert result["b"] > result["a"]


def test_allocate_capital_raises_on_infeasible_min_weight():
    corr = pd.DataFrame({"a": [1.0, 0.0], "b": [0.0, 1.0]}, index=["a", "b"])
    with pytest.raises(ValueError):
        allocate_capital({"a": 1.0, "b": 1.0}, corr, total_capital=10_000, min_weight_pct=60.0)


def test_allocate_capital_raises_on_infeasible_max_weight():
    corr = pd.DataFrame({"a": [1.0, 0.0], "b": [0.0, 1.0]}, index=["a", "b"])
    with pytest.raises(ValueError):
        allocate_capital({"a": 1.0, "b": 1.0}, corr, total_capital=10_000, max_weight_pct=40.0)


def test_allocate_capital_respects_max_weight_cap():
    corr = pd.DataFrame({"a": [1.0, 0.0], "b": [0.0, 1.0]}, index=["a", "b"])
    result = allocate_capital({"a": 5.0, "b": 0.1}, corr, total_capital=10_000, max_weight_pct=60.0)
    assert result["a"] == pytest.approx(6_000)
    assert result["b"] == pytest.approx(4_000)
