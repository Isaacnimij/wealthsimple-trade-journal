"""Educational portfolio analysis page using synthetic or user-supplied public price data.

Run with: streamlit run dashboard.py
The page is intentionally separate from brokerage ingestion and execution.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from wsjournal.portfolio_analytics import (
    analyze_prices,
    calculate_portfolio_returns,
)

st.set_page_config(page_title="Portfolio Analysis | WS Journal", layout="wide")
st.title("Portfolio Analysis")
st.caption(
    "Educational analysis of historical price data. This page does not connect "
    "to brokerage accounts, place orders, or recommend investments."
)


@st.cache_data
def sample_prices() -> pd.DataFrame:
    """Deterministic synthetic prices so the page works without an account or API."""
    rng = np.random.default_rng(2027)
    dates = pd.bdate_range(end=pd.Timestamp.today().normalize(), periods=756)
    parameters = {
        "Asset A": (0.00042, 0.012),
        "Asset B": (0.00030, 0.009),
        "Asset C": (0.00018, 0.006),
        "Asset D": (0.00010, 0.003),
    }
    common = rng.normal(0, 0.004, len(dates))
    data: dict[str, np.ndarray] = {}
    for name, (drift, volatility) in parameters.items():
        shocks = rng.normal(0, volatility, len(dates)) + common * 0.35
        data[name] = 100 * np.cumprod(1 + drift + shocks)
    return pd.DataFrame(data, index=dates)


def load_uploaded_prices(upload) -> pd.DataFrame:
    frame = pd.read_csv(upload)
    if frame.empty or len(frame.columns) < 2:
        raise ValueError("CSV needs a date column and at least one price column.")
    date_col = next(
        (column for column in frame.columns
         if str(column).strip().lower() in {"date", "datetime", "timestamp"}),
        frame.columns[0],
    )
    frame[date_col] = pd.to_datetime(frame[date_col], errors="coerce")
    frame = frame.dropna(subset=[date_col]).set_index(date_col)
    frame = frame.apply(pd.to_numeric, errors="coerce")
    frame = frame.dropna(axis=1, how="all").sort_index()
    if frame.shape[1] == 0:
        raise ValueError("No numeric price columns were found.")
    return frame


with st.sidebar:
    st.header("Price data")
    source = st.radio("Dataset", ["Synthetic example", "Upload CSV"])
    uploaded = None
    if source == "Upload CSV":
        uploaded = st.file_uploader(
            "Historical adjusted-close prices",
            type=["csv"],
            help=(
                "Wide format: one date column followed by one column per asset. "
                "Use public or synthetic data, not brokerage exports or account records."
            ),
        )

try:
    if source == "Upload CSV":
        if uploaded is None:
            st.info("Upload a CSV containing dates and adjusted-close price columns.")
            st.stop()
        prices = load_uploaded_prices(uploaded)
    else:
        prices = sample_prices()

    prices = prices.dropna(how="all")
    if len(prices) < 30:
        st.error("Use at least 30 dated price observations for this demonstration.")
        st.stop()
    if prices.shape[1] > 20:
        st.error("This demonstration supports up to 20 assets at a time.")
        st.stop()
    analysis = analyze_prices(prices)
except (ValueError, TypeError) as exc:
    st.error(f"Could not analyze this dataset: {exc}")
    st.stop()

st.caption(
    f"{len(prices):,} price observations · {prices.shape[1]} assets · "
    f"{prices.index.min().date()} to {prices.index.max().date()}"
)

st.subheader("Asset-level statistics")
metrics = analysis["asset_metrics"].copy()
percent_cols = [
    "total_return", "annualized_return", "annualized_volatility",
    "max_drawdown", "historical_var_95", "historical_cvar_95",
]
display_metrics = metrics.copy()
for column in percent_cols:
    display_metrics[column] = display_metrics[column].map(
        lambda value: f"{value:.2%}" if pd.notna(value) else "—"
    )
for column in ["sharpe_ratio", "sortino_ratio"]:
    display_metrics[column] = display_metrics[column].map(
        lambda value: f"{value:.2f}" if pd.notna(value) else "—"
    )
st.dataframe(display_metrics, use_container_width=True)

st.subheader("Illustrative portfolio")
st.write(
    "Set static weights for a simple historical comparison. Weights must total "
    "100%; this is not a rebalancing or trading simulator."
)
weight_frame = pd.DataFrame({
    "asset": list(prices.columns),
    "weight": [1 / len(prices.columns)] * len(prices.columns),
})
edited = st.data_editor(
    weight_frame,
    hide_index=True,
    use_container_width=True,
    disabled=["asset"],
    column_config={
        "weight": st.column_config.NumberColumn(
            "Weight (0–1)", min_value=0.0, max_value=1.0, step=0.05,
            format="%.2f",
        )
    },
    key="portfolio_weights",
)
weights = dict(zip(edited["asset"], edited["weight"].astype(float)))
weight_total = float(sum(weights.values()))

if not np.isclose(weight_total, 1.0, atol=1e-6):
    st.warning(f"Weights currently total {weight_total:.1%}. Adjust them to exactly 100%.")
    st.stop()

portfolio_returns = calculate_portfolio_returns(analysis["returns"], weights)
portfolio_metrics = analyze_prices(
    prices[list(weights)],
    weights=weights,
)["portfolio_metrics"].iloc[0]

c1, c2, c3, c4 = st.columns(4)
c1.metric("Annualized return", f"{portfolio_metrics['annualized_return']:.2%}")
c2.metric("Annualized volatility", f"{portfolio_metrics['annualized_volatility']:.2%}")
c3.metric("Maximum drawdown", f"{portfolio_metrics['max_drawdown']:.2%}")
c4.metric("Historical CVaR 95%", f"{portfolio_metrics['historical_cvar_95']:.2%}")

growth = (1 + portfolio_returns).cumprod()
asset_growth = (1 + analysis["returns"]).cumprod()
fig = go.Figure()
fig.add_trace(go.Scatter(
    x=growth.index, y=growth, mode="lines", name="Illustrative portfolio"
))
for asset in asset_growth.columns:
    fig.add_trace(go.Scatter(
        x=asset_growth.index, y=asset_growth[asset],
        mode="lines", name=asset, opacity=0.55,
    ))
fig.update_layout(
    title="Growth of 1 unit (historical illustration)",
    xaxis_title="Date",
    yaxis_title="Value",
    legend_title="Series",
    hovermode="x unified",
)
st.plotly_chart(fig, use_container_width=True)

corr = analysis["correlation"]
heatmap = px.imshow(
    corr, text_auto=".2f", zmin=-1, zmax=1, color_continuous_scale="RdBu",
    title="Historical return correlation",
)
st.plotly_chart(heatmap, use_container_width=True)

st.subheader("What the metrics describe")
st.markdown(
    "- **Volatility** measures variation in periodic returns; it does not predict future movement.\n"
    "- **Maximum drawdown** is the largest peak-to-trough decline in the observed sample.\n"
    "- **Historical VaR 95%** is the 5th-percentile loss threshold in the sample.\n"
    "- **Historical CVaR 95%** is the average loss among observations at or below that threshold.\n"
    "- **Correlation** describes how returns moved together in this sample; it can change."
)
st.caption(
    "Assumptions: simple returns, static weights, complete observations for "
    "weighted assets, 252 periods per year, and no fees, taxes, slippage, cash "
    "flows, or rebalancing. Historical results are not forecasts."
)
