"""Simple hypothetical stress and estimation-sensitivity tools."""

from __future__ import annotations

import math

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
    if not weights or not math.isclose(sum(weights.values()), 1.0, abs_tol=1e-8):
        raise ValueError("weights must be non-empty and sum to 1")
    if any(not math.isfinite(value) or value < 0 for value in weights.values()):
        raise ValueError("weights must be finite and non-negative")

    rows = {}
    for scenario, shocks in scenarios.items():
        unknown = set(shocks) - set(weights)
        if unknown:
            raise ValueError(f"scenario references unknown assets: {sorted(unknown)}")
        if any(not math.isfinite(value) or value < -1 for value in shocks.values()):
            raise ValueError("shocks must be finite returns of at least -100%")
        rows[scenario] = sum(
            weights[asset] * shocks.get(asset, 0.0) for asset in weights
        )
    return pd.DataFrame.from_dict(rows, orient="index", columns=["portfolio_return"])


def training_window_sensitivity(
    prices: pd.DataFrame,
    fractions: tuple[float, ...] = (0.5, 0.6, 0.7, 0.8, 0.9),
) -> pd.DataFrame:
    """Show how optimized weights change with the training-window length."""
    rows = {}
    for fraction in fractions:
        if not 0.5 <= fraction <= 0.9:
            raise ValueError("training fractions must be between 0.5 and 0.9")
        split = int(len(prices) * fraction)
        weights = minimum_volatility_weights(prices.iloc[:split])
        rows[f"{fraction:.0%}"] = weights
    return pd.DataFrame.from_dict(rows, orient="index").fillna(0.0)
