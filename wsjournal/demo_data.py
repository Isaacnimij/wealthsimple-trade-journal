"""Deterministic fictional price data for the educational Streamlit labs."""

import numpy as np
import pandas as pd


def sample_prices() -> pd.DataFrame:
    """Create reproducible, correlated daily prices for four fictional assets."""
    rng = np.random.default_rng(20270101)
    dates = pd.bdate_range(end=pd.Timestamp.today().normalize(), periods=756)
    market = rng.normal(0.00035, 0.009, len(dates))
    specifications = {
        "Broad Market": (0.00025, 0.0060, 0.85),
        "Growth": (0.00045, 0.0120, 1.15),
        "Defensive": (0.00020, 0.0045, 0.55),
        "Bonds": (0.00010, 0.0025, -0.10),
    }
    prices = {}
    for name, (drift, volatility, beta) in specifications.items():
        noise = rng.normal(0, volatility, len(dates))
        daily_returns = drift + beta * market + noise
        prices[name] = 100 * np.cumprod(1 + daily_returns)
    return pd.DataFrame(prices, index=dates)
