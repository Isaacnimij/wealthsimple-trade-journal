"""Out-of-sample evaluation for the synthetic educational portfolio labs."""

from __future__ import annotations

import pandas as pd

from wsjournal.portfolio_analytics import (
    calculate_metrics,
    calculate_portfolio_returns,
    calculate_returns,
)
from wsjournal.portfolio_optimization import minimum_volatility_weights


def out_of_sample_comparison(
    prices: pd.DataFrame, train_fraction: float = 0.7
) -> dict[str, pd.DataFrame | dict[str, float] | pd.Timestamp]:
    """Fit weights on an early price window and evaluate them on later returns.

    Input rows are sorted chronologically before splitting. The first held-out
    return includes the move from the final training close to the first test
    close. Test prices are never passed to the optimizer.
    """
    if not isinstance(prices, pd.DataFrame):
        raise TypeError("prices must be a pandas DataFrame")
    if not 0.5 <= train_fraction <= 0.9:
        raise ValueError("train_fraction must be between 0.5 and 0.9")
    if not prices.index.is_unique:
        raise ValueError("price dates must be unique")

    clean = prices.apply(pd.to_numeric, errors="coerce")
    clean = clean.replace([float("inf"), float("-inf")], float("nan"))
    clean = clean.dropna(how="any").sort_index()
    all_returns = calculate_returns(clean)

    split = int(len(clean) * train_fraction)
    if split < 30 or len(clean) - split < 2:
        raise ValueError("need at least 30 training prices and 2 test prices")

    train_prices = clean.iloc[:split]
    split_date = clean.index[split]
    test_returns = all_returns.loc[all_returns.index >= split_date]
    if len(test_returns) < 2:
        raise ValueError("need at least 2 complete held-out return observations")

    optimized_weights = minimum_volatility_weights(train_prices)
    assets = list(train_prices.columns)
    equal_weights = {asset: 1.0 / len(assets) for asset in assets}

    equal = calculate_portfolio_returns(test_returns, equal_weights)
    optimized = calculate_portfolio_returns(test_returns, optimized_weights)
    metrics = pd.DataFrame({
        "Equal weight": calculate_metrics(equal).iloc[0],
        "Minimum volatility": calculate_metrics(optimized).iloc[0],
    }).T

    return {
        "weights": optimized_weights,
        "metrics": metrics,
        "returns": pd.DataFrame({
            "Equal weight": equal,
            "Minimum volatility": optimized,
        }),
        "split_date": split_date,
    }
