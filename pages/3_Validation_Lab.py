"""Evaluate optimizer weights on a held-out synthetic price period."""

import plotly.express as px
import streamlit as st

from wsjournal.demo_data import sample_prices
from wsjournal.portfolio_validation import out_of_sample_comparison

st.set_page_config(page_title="Validation Lab", layout="wide")
st.title("Out-of-Sample Validation Lab")
st.caption("A synthetic-data demonstration of chronological model evaluation.")
st.warning(
    "This is an educational software demo, not an investment recommendation. "
    "All prices are fictional and no account or brokerage data is used."
)

train_fraction = st.slider(
    "Training period share", min_value=0.5, max_value=0.9,
    value=0.7, step=0.05,
)
try:
    result = out_of_sample_comparison(
        sample_prices(), train_fraction=float(train_fraction)
    )
except (ImportError, ValueError, TypeError, RuntimeError) as exc:
    st.error(f"Could not run the validation: {exc}")
    st.stop()

st.write(
    f"Weights are estimated using prices before **{result['split_date']:%Y-%m-%d}**. "
    "They are then held constant throughout the test period."
)
st.subheader("Weights learned from training data")
st.dataframe(
    [{"Asset": asset, "Weight": weight}
     for asset, weight in result["weights"].items()],
    use_container_width=True,
    hide_index=True,
)

st.subheader("Held-out performance comparison")
metrics = result["metrics"][
    ["annualized_return", "annualized_volatility", "max_drawdown",
     "historical_var_95", "historical_cvar_95"]
]
st.dataframe(metrics.style.format("{:.2%}"), use_container_width=True)
wealth = (1 + result["returns"]).cumprod()
wealth.index.name = "Date"
st.plotly_chart(
    px.line(
        wealth.reset_index().melt(id_vars="Date", var_name="Method",
                                  value_name="Growth of $1"),
        x="Date", y="Growth of $1", color="Method",
        title="Held-out synthetic growth of $1",
    ),
    use_container_width=True,
)
st.caption(
    "The optimizer only receives the training prices. The first test return "
    "starts at the final training close. Historical test results remain "
    "sample-dependent and are not forecasts."
)
