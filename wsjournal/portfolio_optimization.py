"""Optional educational optimizers built on PyPortfolioOpt.

The functions operate on fictional or public historical prices only. They do
not connect to accounts, forecast future performance, or execute trades.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from wsjournal.portfolio_analytics import calculate_returns


def minimum_volatility_weights(prices: pd.DataFrame) -> dict[str, float]:
    """Find long-only minimum-variance weights from historical prices.

    Uses Ledoit-Wolf covariance shrinkage and fully invested [0, 1] bounds.
    At least 30 complete price observations are required.
    """
    if not isinstance(prices, pd.DataFrame):
        raise TypeError("prices must be a pandas DataFrame")
    if prices.shape[1] < 2:
        raise ValueError("at least two assets are required")
    clean = prices.apply(pd.to_numeric, errors="coerce")
    clean = clean.replace([np.inf, -np.inf], np.nan).dropna(how="any")
    if len(clean) < 30:
        raise ValueError("at least 30 complete price observations are required")
    calculate_returns(clean)  # shared validation for positive prices and unique columns

    try:
        from pypfopt import risk_models
        from pypfopt.efficient_frontier import EfficientFrontier
    except ImportError as exc:
        raise ImportError(
            "Install the optional optimizer dependencies with "
            "'pip install -r requirements-optimization.txt'."
        ) from exc

    covariance = risk_models.CovarianceShrinkage(
        clean, returns_data=False, frequency=252
    ).ledoit_wolf()
    optimizer = EfficientFrontier(None, covariance, weight_bounds=(0.0, 1.0))
    optimizer.min_volatility()
    weights = optimizer.clean_weights(cutoff=1e-6, rounding=8)

    total = sum(weights.values())
    if not np.isfinite(total) or total <= 0:
        raise ValueError("optimizer returned invalid weights")
    normalized = {asset: float(weight / total) for asset, weight in weights.items()}
    return normalized
