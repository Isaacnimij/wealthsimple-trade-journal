import pandas as pd
import pytest

from wsjournal.demo_data import sample_prices
from wsjournal.portfolio_validation import out_of_sample_comparison


def test_holdout_evaluation_returns_metrics_and_test_series():
    result = out_of_sample_comparison(sample_prices(), train_fraction=0.7)

    assert set(result["weights"]) == set(sample_prices().columns)
    assert result["metrics"].index.tolist() == [
        "Equal weight", "Minimum volatility"
    ]
    assert len(result["returns"]) >= 2
    assert result["returns"].index.min() >= result["split_date"]


def test_future_prices_do_not_change_training_weights():
    prices = sample_prices()
    changed_future = prices.copy()
    changed_future.iloc[530:] = changed_future.iloc[530:] * 1.8

    original = out_of_sample_comparison(prices)
    changed = out_of_sample_comparison(changed_future)

    assert original["weights"] == pytest.approx(changed["weights"])


def test_holdout_requires_valid_split():
    with pytest.raises(ValueError, match="between 0.5 and 0.9"):
        out_of_sample_comparison(sample_prices(), train_fraction=0.4)


def test_holdout_requires_enough_data():
    prices = pd.DataFrame({"A": range(1, 40), "B": range(2, 41)})
    with pytest.raises(ValueError, match="30 training prices"):
        out_of_sample_comparison(prices, train_fraction=0.5)
