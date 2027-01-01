import numpy as np
import pandas as pd
import pytest

from wsjournal.demo_data import sample_prices
from wsjournal.portfolio_optimization import minimum_volatility_weights


def test_minimum_volatility_weights_are_long_only_and_fully_invested():
    weights = minimum_volatility_weights(sample_prices())
    assert set(weights) == set(sample_prices().columns)
    assert all(np.isfinite(value) and 0 <= value <= 1 for value in weights.values())
    assert sum(weights.values()) == pytest.approx(1.0, abs=1e-8)


def test_minimum_volatility_requires_two_assets():
    prices = pd.DataFrame({"only": np.linspace(100, 130, 40)})
    with pytest.raises(ValueError, match="at least two assets"):
        minimum_volatility_weights(prices)


def test_minimum_volatility_requires_enough_complete_observations():
    prices = pd.DataFrame({
        "A": np.linspace(100, 130, 20),
        "B": np.linspace(80, 95, 20),
    })
    with pytest.raises(ValueError, match="30 complete"):
        minimum_volatility_weights(prices)
