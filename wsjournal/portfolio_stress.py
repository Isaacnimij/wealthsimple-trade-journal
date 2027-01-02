"""Simple hypothetical stress and estimation-sensitivity tools."""

from __future__ import annotations

import math
from numbers import Real

import pandas as pd

from wsjournal.portfolio_optimization import minimum_volatility_weights


def stress_scenarios(
    weights: dict[str, float],
    scenarios: dict[str, dict[str, float]],
) -> pd.DataFrame:
    """Calculate one-period portfolio returns under explicit asset-level shocks.

    Shock values are simple returns, such as -0.10 for a hypothetical 10% fall.
    These are illustrative arithmetic scenarios, not forecasts.
    """
    if not isinstance(weights, dict) or not weights:
        raise ValueError("weights must be a non-empty dictionary")
    if not isinstance(scenarios, dict) or not scenarios:
        raise ValueError("scenarios must be a non-empty dictionary")
    if any(
        not isinstance(value, Real) or not math.isfinite(value) or value < 0
        for value in weights.values()
    ):
        raise ValueError("weights must be finite non-negative numbers")
    if not math.isclose(sum(weights.values()), 1.0, abs_tol=1e-8):
        raise ValueError("weights must sum to 1")

    rows = {}
    for scenario, shocks in scenarios.items():
        if not isinstance(shocks, dict):
            raise ValueError(f"shocks for {scenario!r} must be a dictionary")
        unknown = set(shocks) - set(weights)
        if unknown:
            raise ValueError(f"scenario references unknown assets: {sorted(unknown)}")
        if any(
            not isinstance(value, Real)
            or not math.isfinite(value)
            or value < -1
            for value in shocks.values()
        ):
            raise ValueError("shocks must be finite numeric returns of at least -100%")
        rows[scenario] = sum(
            weights[asset] * shocks.get(asset, 0.0) for asset in weights
        )
    return pd.DataFrame.from_dict(rows, orient="index", columns=["portfolio_return"])


def training_window_sensitivity(
    prices: pd.DataFrame,
    fractions: tuple[float, ...] = (0.5, 0.6, 0.7, 0.8, 0.9),
) -> pd.DataFrame:
    """Show how optimized weights change with the training-window length."""
    if not isinstance(prices, pd.DataFrame):
        raise TypeError("prices must be a pandas DataFrame")
    if not fractions:
        raise ValueError("at least one training fraction is required")
    if len(set(fractions)) != len(fractions):
        raise ValueError("training fractions must be unique")

    rows = {}
    for fraction in fractions:
        if not isinstance(fraction, Real) or not math.isfinite(fraction):
            raise ValueError("training fractions must be finite numbers")
        if not 0.5 <= fraction <= 0.9:
            raise ValueError("training fractions must be between 0.5 and 0.9")
        split = int(len(prices) * fraction)
        weights = minimum_volatility_weights(prices.iloc[:split])
        rows[f"{fraction:.0%}"] = weights
    return pd.DataFrame.from_dict(rows, orient="index").fillna(0.0)
