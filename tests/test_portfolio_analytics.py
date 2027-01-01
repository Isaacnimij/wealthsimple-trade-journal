import numpy as np
import pandas as pd
import pytest

from wsjournal.portfolio_analytics import (
    analyze_prices,
    calculate_metrics,
    calculate_portfolio_returns,
    calculate_returns,
)


def sample_prices():
    index = pd.date_range("2025-01-01", periods=5, freq="B")
    return pd.DataFrame(
        {
            "ALPHA": [100.0, 101.0, 100.0, 103.0, 104.0],
            "BETA": [50.0, 50.5, 51.0, 50.0, 51.0],
        },
        index=index,
    )


def test_calculate_returns_uses_price_changes():
    returns = calculate_returns(sample_prices())
    assert len(returns) == 4
    assert returns.iloc[0]["ALPHA"] == pytest.approx(0.01)


def test_metrics_report_expected_fields_and_bounded_drawdown():
    returns = calculate_returns(sample_prices())
    metrics = calculate_metrics(returns)
    assert {
        "total_return",
        "annualized_return",
        "annualized_volatility",
        "sharpe_ratio",
        "sortino_ratio",
        "max_drawdown",
        "historical_var_95",
        "historical_cvar_95",
    }.issubset(metrics.columns)
    assert metrics.loc["ALPHA", "max_drawdown"] <= 0
    assert metrics.loc["ALPHA", "historical_cvar_95"] >= 0


def test_static_portfolio_weights_are_applied():
    returns = calculate_returns(sample_prices())
    portfolio = calculate_portfolio_returns(returns, {"ALPHA": 0.6, "BETA": 0.4})
    expected = returns["ALPHA"] * 0.6 + returns["BETA"] * 0.4
    pd.testing.assert_series_equal(portfolio, expected.rename("portfolio"))


def test_weights_must_sum_to_one():
    returns = calculate_returns(sample_prices())
    with pytest.raises(ValueError, match="sum to 1"):
        calculate_portfolio_returns(returns, {"ALPHA": 0.7, "BETA": 0.4})


def test_analyze_prices_includes_portfolio_and_correlation():
    result = analyze_prices(sample_prices(), {"ALPHA": 0.5, "BETA": 0.5})
    assert result["correlation"].shape == (2, 2)
    assert "portfolio_metrics" in result
    assert result["portfolio_metrics"].loc["portfolio", "observations"] == 4


def test_invalid_prices_are_rejected():
    prices = pd.DataFrame({"ALPHA": [100.0, 0.0]})
    with pytest.raises(ValueError, match="positive"):
        calculate_returns(prices)
