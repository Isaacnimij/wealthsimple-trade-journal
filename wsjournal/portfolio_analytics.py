"""Educational portfolio analytics for historical price series.

This module is deliberately independent of brokerage ingestion and order
execution. It accepts a pandas DataFrame of adjusted historical prices and
computes descriptive risk/performance statistics for research and learning.

Returns are simple daily returns. Portfolio weights are static and must sum
to one; this is a simplified model, not a trading or tax engine.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd


def _validate_prices(prices: pd.DataFrame) -> pd.DataFrame:
    if not isinstance(prices, pd.DataFrame):
        raise TypeError("prices must be a pandas DataFrame")
    if prices.empty or prices.shape[1] == 0:
        raise ValueError("prices must contain at least one asset and two dates")
    if not prices.columns.is_unique:
        raise ValueError("asset columns must be unique")

    clean = prices.copy()
    clean = clean.apply(pd.to_numeric, errors="coerce")
    clean = clean.replace([np.inf, -np.inf], np.nan).dropna(how="all")
    clean = clean.sort_index()

    if len(clean) < 2:
        raise ValueError("prices must contain at least two usable dates")
    if (clean.dropna(how="all") <= 0).any().any():
        raise ValueError("prices must be positive")
    return clean


def calculate_returns(prices: pd.DataFrame) -> pd.DataFrame:
    """Calculate simple period returns from positive asset prices."""
    clean = _validate_prices(prices)
    returns = clean.pct_change(fill_method=None)
    return returns.replace([np.inf, -np.inf], np.nan).dropna(how="all")


def calculate_metrics(
    returns: pd.Series | pd.DataFrame,
    periods_per_year: int = 252,
    risk_free_rate: float = 0.0,
) -> pd.DataFrame:
    """Calculate annualized performance and historical downside-risk metrics.

    risk_free_rate is an annual decimal rate (for example, 0.02 means 2%).
    VaR and CVaR are reported as positive loss magnitudes at the 5% tail.
    """
    if periods_per_year <= 0:
        raise ValueError("periods_per_year must be positive")
    if not math.isfinite(risk_free_rate):
        raise ValueError("risk_free_rate must be finite")

    frame = returns.to_frame() if isinstance(returns, pd.Series) else returns.copy()
    if not isinstance(frame, pd.DataFrame) or frame.empty:
        raise ValueError("returns must contain at least one series")
    frame = frame.apply(pd.to_numeric, errors="coerce")
    frame = frame.replace([np.inf, -np.inf], np.nan)

    rows: dict[str, dict[str, float | int]] = {}
    daily_rf = risk_free_rate / periods_per_year

    for name in frame.columns:
        series = frame[name].dropna()
        if series.empty:
            continue
        if (series < -1).any():
            raise ValueError("period returns cannot be less than -100%")

        count = len(series)
        total_return = float((1.0 + series).prod() - 1.0)
        annualized_return = (
            float((1.0 + total_return) ** (periods_per_year / count) - 1.0)
            if total_return > -1.0 else -1.0
        )
        volatility = (
            float(series.std(ddof=1) * math.sqrt(periods_per_year))
            if count > 1 else 0.0
        )
        excess = series - daily_rf
        sharpe = (
            float(excess.mean() / series.std(ddof=1) * math.sqrt(periods_per_year))
            if count > 1 and series.std(ddof=1) > 0 else 0.0
        )
        downside = np.minimum(excess.to_numpy(dtype=float), 0.0)
        downside_deviation = float(np.sqrt(np.mean(downside ** 2)) * math.sqrt(periods_per_year))
        sortino = (
            float(excess.mean() * periods_per_year / downside_deviation)
            if downside_deviation > 0 else 0.0
        )

        wealth = (1.0 + series).cumprod()
        running_peak = wealth.cummax().clip(lower=1.0)
        drawdowns = wealth / running_peak - 1.0
        cutoff = float(series.quantile(0.05))
        tail = series[series <= cutoff]

        rows[str(name)] = {
            "observations": count,
            "total_return": total_return,
            "annualized_return": annualized_return,
            "annualized_volatility": volatility,
            "sharpe_ratio": sharpe,
            "sortino_ratio": sortino,
            "max_drawdown": float(drawdowns.min()),
            "historical_var_95": max(0.0, -cutoff),
            "historical_cvar_95": max(0.0, -float(tail.mean())),
        }

    if not rows:
        raise ValueError("returns contain no usable observations")
    return pd.DataFrame.from_dict(rows, orient="index").rename_axis("asset")


def calculate_portfolio_returns(
    returns: pd.DataFrame,
    weights: dict[str, float],
) -> pd.Series:
    """Apply static fully-invested weights to aligned asset returns."""
    if not weights:
        raise ValueError("weights cannot be empty")
    if not set(weights).issubset(returns.columns):
        missing = sorted(set(weights) - set(returns.columns))
        raise ValueError(f"weights reference missing assets: {missing}")

    values = np.asarray(list(weights.values()), dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("weights must be finite")
    if not np.isclose(values.sum(), 1.0, atol=1e-8):
        raise ValueError("weights must sum to 1")

    selected = returns[list(weights)].apply(pd.to_numeric, errors="coerce")
    aligned = selected.replace([np.inf, -np.inf], np.nan).dropna(how="any")
    if aligned.empty:
        raise ValueError("no dates have complete returns for all weighted assets")

    weight_series = pd.Series(weights, dtype=float)
    portfolio = aligned.mul(weight_series, axis="columns").sum(axis=1)
    portfolio.name = "portfolio"
    return portfolio


def analyze_prices(
    prices: pd.DataFrame,
    weights: dict[str, float] | None = None,
    periods_per_year: int = 252,
    risk_free_rate: float = 0.0,
) -> dict[str, pd.DataFrame | pd.Series]:
    """Return asset metrics, correlation, and optional static portfolio metrics."""
    returns = calculate_returns(prices)
    result: dict[str, pd.DataFrame | pd.Series] = {
        "returns": returns,
        "asset_metrics": calculate_metrics(returns, periods_per_year, risk_free_rate),
        "correlation": returns.corr(),
    }
    if weights is not None:
        portfolio_returns = calculate_portfolio_returns(returns, weights)
        result["portfolio_returns"] = portfolio_returns
        result["portfolio_metrics"] = calculate_metrics(
            portfolio_returns, periods_per_year, risk_free_rate
        )
    return result
