"""Educational portfolio analysis page using synthetic data only.

This page is independent of the trade journal and does not connect to
brokerage accounts, ingest account statements, or place orders.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from wsjournal.portfolio_analytics import (
    calculate_metrics,
    calculate_portfolio_returns,
    calculate_returns,
)

st.set_page_config(page_title="Portfolio Analysis Lab", layout="wide")
st.title("Portfolio Analysis Lab")
st.caption(
    "Educational sandbox · deterministic synthetic data · no brokerage connection"
)

st.warning(
    "This page uses fictional assets and generated prices. Results demonstrate "
    "historical calculations, not forecasts or investment recommendations."
)


@st.cache_data
def sample_prices() -> pd.DataFrame:
    """Create reproducible, correlated daily price series for four fictional assets."""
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


prices = sample_prices()
returns = calculate_returns(prices)
assets = list(prices.columns)

st.subheader("Synthetic price history")
price_fig = go.Figure()
for asset in assets:
    normalized = prices[asset] / prices[asset].iloc[0] * 100
    price_fig.add_trace(go.Scatter(x=prices.index, y=normalized, name=asset))
price_fig.update_layout(
    xaxis_title="Date",
    yaxis_title="Indexed value (start = 100)",
    legend_title="Fictional asset",
    height=390,
)
st.plotly_chart(price_fig, use_container_width=True)

st.subheader("Explore a hypothetical allocation")
st.caption(
    "Set relative weights below. The app normalizes them to 100%; this is a "
    "static historical model with no rebalancing, fees, or taxes."
)

columns = st.columns(len(assets))
raw_weights = {}
for column, asset in zip(columns, assets):
    raw_weights[asset] = column.slider(
        asset, min_value=0, max_value=100, value=25, step=5, key=f"weight_{asset}"
    )

weight_total = sum(raw_weights.values())
if weight_total == 0:
    st.error("Allocate at least some weight to one asset.")
    st.stop()

weights = {asset: value / weight_total for asset, value in raw_weights.items()}
st.write(
    "Normalized allocation: "
    + " · ".join(f"{asset}: {weight:.0%}" for asset, weight in weights.items())
)

risk_free_rate = st.number_input(
    "Illustrative annual risk-free rate (%)",
    min_value=0.0,
    max_value=20.0,
    value=0.0,
    step=0.25,
) / 100

portfolio_returns = calculate_portfolio_returns(returns, weights)
asset_metrics = calculate_metrics(returns, risk_free_rate=risk_free_rate)
portfolio_metrics = calculate_metrics(
    portfolio_returns, risk_free_rate=risk_free_rate
).iloc[0]

st.subheader("Historical risk and performance")
metric_columns = st.columns(4)
metric_columns[0].metric("Total return", f"{portfolio_metrics['total_return']:.1%}")
metric_columns[1].metric(
    "Annualized volatility", f"{portfolio_metrics['annualized_volatility']:.1%}"
)
metric_columns[2].metric("Sharpe ratio", f"{portfolio_metrics['sharpe_ratio']:.2f}")
metric_columns[3].metric("Maximum drawdown", f"{portfolio_metrics['max_drawdown']:.1%}")

st.caption(
    "Annualized figures assume 252 trading periods per year. Historical VaR/CVaR "
    "are empirical estimates and are not worst-case loss limits."
)

wealth = (1 + portfolio_returns).cumprod() * 100
wealth_fig = go.Figure(
    go.Scatter(x=wealth.index, y=wealth, name="Hypothetical portfolio")
)
wealth_fig.update_layout(
    xaxis_title="Date", yaxis_title="Growth of 100 units", height=320
)
st.plotly_chart(wealth_fig, use_container_width=True)

left, right = st.columns(2)
with left:
    st.markdown("**Asset-level metrics**")
    display_metrics = asset_metrics.copy()
    display_metrics["total_return"] = display_metrics["total_return"].map(
        lambda value: f"{value:.1%}"
    )
    for column in (
        "annualized_return",
        "annualized_volatility",
        "max_drawdown",
        "historical_var_95",
        "historical_cvar_95",
    ):
        display_metrics[column] = display_metrics[column].map(
            lambda value: f"{value:.1%}"
        )
    for column in ("sharpe_ratio", "sortino_ratio"):
        display_metrics[column] = display_metrics[column].map(
            lambda value: f"{value:.2f}"
        )
    st.dataframe(display_metrics, use_container_width=True)

with right:
    st.markdown("**Asset return correlation**")
    correlation = returns.corr()
    correlation_fig = go.Figure(
        go.Heatmap(
            z=correlation.values,
            x=correlation.columns,
            y=correlation.index,
            zmin=-1,
            zmax=1,
            colorscale="RdBu",
            colorbar_title="Correlation",
        )
    )
    correlation_fig.update_layout(height=390)
    st.plotly_chart(correlation_fig, use_container_width=True)

st.subheader("Rule-based observations")
observations = []
volatility = float(portfolio_metrics["annualized_volatility"])
drawdown = float(portfolio_metrics["max_drawdown"])
if volatility >= 0.20:
    observations.append(
        "The modeled portfolio has relatively high annualized volatility "
        "in this synthetic sample."
    )
elif volatility <= 0.08:
    observations.append(
        "The modeled portfolio has relatively low annualized volatility "
        "in this synthetic sample."
    )
else:
    observations.append(
        "The modeled portfolio's annualized volatility falls between the "
        "illustrative low and high thresholds."
    )

if drawdown <= -0.20:
    observations.append(
        "The largest historical peak-to-trough decline in this sample exceeded 20%."
    )
else:
    observations.append(
        "The largest historical peak-to-trough decline in this sample was "
        "less than 20%."
    )

largest_weight = max(weights, key=weights.get)
if weights[largest_weight] >= 0.60:
    observations.append(
        f"{largest_weight} represents at least 60% of the modeled allocation, "
        "so the result is concentrated in that asset."
    )
else:
    observations.append(
        "No single fictional asset represents 60% or more of the allocation."
    )

average_correlation = correlation.where(
    ~np.eye(len(correlation), dtype=bool)
).stack().mean()
observations.append(
    f"The average pairwise historical correlation in this sample is "
    f"{average_correlation:.2f}; correlation is not constant over time."
)

for observation in observations:
    st.markdown(f"- {observation}")

st.caption(
    "Method limits: static weights, synthetic daily returns, no transaction "
    "costs, taxes, cash flows, rebalancing, changing correlations, or forward "
    "forecasting. This is a software-learning tool, not financial advice."
)
