"""Compare equal-weight and minimum-volatility methods on fictional data."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from wsjournal.demo_data import sample_prices
from wsjournal.portfolio_analytics import calculate_metrics, calculate_portfolio_returns

try:
    from wsjournal.portfolio_optimization import minimum_volatility_weights
except ImportError as exc:
    st.error(str(exc))
    st.stop()

st.set_page_config(page_title="Optimization Lab", layout="wide")
st.title("Optimization Lab")
st.caption("A software-learning demonstration using fictional assets and synthetic prices.")
st.warning(
    "Optimization results are sensitive to historical inputs and assumptions. "
    "This lab does not produce investment recommendations or forecasts."
)

prices = sample_prices()
returns = (prices / prices.shift(1) - 1).dropna()
assets = list(prices.columns)
equal_weights = {asset: 1.0 / len(assets) for asset in assets}

try:
    optimized_weights = minimum_volatility_weights(prices)
    equal_returns = calculate_portfolio_returns(returns, equal_weights)
    optimized_returns = calculate_portfolio_returns(returns, optimized_weights)
    equal_metrics = calculate_metrics(equal_returns).iloc[0]
    optimized_metrics = calculate_metrics(optimized_returns).iloc[0]
except (ImportError, ValueError, TypeError, RuntimeError) as exc:
    st.error(f"Could not run the demonstration: {exc}")
    st.stop()

st.subheader("Allocation comparison")
weight_data = pd.DataFrame({
    "Asset": assets,
    "Equal weight": [equal_weights[asset] for asset in assets],
    "Minimum volatility": [optimized_weights[asset] for asset in assets],
})
st.dataframe(
    weight_data.style.format({
        "Equal weight": "{:.1%}",
        "Minimum volatility": "{:.1%}",
    }),
    use_container_width=True,
    hide_index=True,
)
chart_data = weight_data.melt(
    id_vars="Asset", var_name="Method", value_name="Weight"
)
st.plotly_chart(
    px.bar(chart_data, x="Asset", y="Weight", color="Method", barmode="group",
           title="Synthetic allocation weights"),
    use_container_width=True,
)

st.subheader("Historical sample statistics")
metrics = pd.DataFrame({
    "Equal weight": equal_metrics,
    "Minimum volatility": optimized_metrics,
}).T[["annualized_return", "annualized_volatility", "max_drawdown",
      "historical_var_95", "historical_cvar_95"]]
st.dataframe(
    metrics.style.format("{:.2%}"),
    use_container_width=True,
)
st.caption(
    "Method: Ledoit-Wolf covariance shrinkage, long-only weights between 0% and "
    "100%, and a fully invested allocation. The optimizer minimizes estimated "
    "variance from the same historical sample; it does not know future returns."
)
st.caption(
    "This is an academic comparison, not a forecast or recommendation. "
    "Different samples, estimation windows, constraints, and market conditions "
    "can produce very different results."
)
