"""Hypothetical stress scenarios and training-window sensitivity."""

import plotly.express as px
import streamlit as st

from wsjournal.demo_data import sample_prices
from wsjournal.portfolio_optimization import minimum_volatility_weights
from wsjournal.portfolio_stress import stress_scenarios, training_window_sensitivity

st.set_page_config(page_title="Stress & Sensitivity Lab", layout="wide")
st.title("Stress Testing & Sensitivity Lab")
st.caption("Hypothetical arithmetic scenarios using fictional assets and prices.")
st.warning(
    "Scenarios are illustrative, not forecasts or recommendations. "
    "No brokerage accounts or personal holdings are used."
)

prices = sample_prices()
try:
    weights = minimum_volatility_weights(prices.iloc[: int(len(prices) * 0.7)])
    scenarios = {
        "Broad market decline": {asset: -0.10 for asset in weights},
        "Growth shock": {"Growth": -0.20},
        "Bond shock": {"Bonds": -0.08},
        "Mixed shock": {
            "Broad Market": -0.08, "Growth": -0.18,
            "Defensive": -0.04, "Bonds": 0.02,
        },
    }
    stress = stress_scenarios(weights, scenarios)
    sensitivity = training_window_sensitivity(prices)
except (ImportError, ValueError, TypeError, RuntimeError) as exc:
    st.error(f"Could not run the demonstration: {exc}")
    st.stop()

st.subheader("Hypothetical one-period portfolio shocks")
st.write("Weights are estimated from the first 70% of the synthetic price history.")
st.dataframe(
    stress.style.format("{:.2%}"),
    use_container_width=True,
)
st.plotly_chart(
    px.bar(
        stress.reset_index(names="Scenario"),
        x="Scenario", y="portfolio_return",
        title="Weighted portfolio return under each hypothetical scenario",
    ),
    use_container_width=True,
)

st.subheader("Sensitivity to the training-window length")
st.write(
    "The table refits the optimizer using different chronological training "
    "windows. Changes indicate estimation sensitivity, not a better or worse "
    "future outcome."
)
st.dataframe(
    sensitivity.style.format("{:.1%}"),
    use_container_width=True,
)
st.caption(
    "Stress shocks are simple weighted one-period returns. They omit "
    "liquidity, transaction costs, taxes, dynamic correlations, and market "
    "feedback. Synthetic results should not be generalized to real markets."
)
