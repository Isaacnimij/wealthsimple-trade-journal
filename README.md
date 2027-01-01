## Educational portfolio analysis page

The separate **Portfolio Analysis** page under Streamlit's multipage navigation
demonstrates returns, volatility, drawdowns, Sharpe/Sortino ratios, historical
VaR/CVaR, and correlation. It starts with deterministic synthetic price
histories, so it works without an account, credentials, or a market-data API.

You can also upload a CSV of public or synthetic adjusted-close prices. Use a
wide table with one date column and one column per asset:

```csv
Date,Asset A,Asset B
2025-01-02,100.00,80.00
2025-01-03,101.20,79.50
2025-01-06,100.80,80.40
```

The allocation controls apply static weights to the selected historical
series. The page is independent of the journal database and does not connect
to brokerage accounts, import account statements, forecast returns, or place
orders. Do not upload account statements or personal financial records.

Run it with the same command:

```bash
streamlit run dashboard.py
```

Select **Portfolio Analysis** in Streamlit's page navigation. The existing
trade journal remains separate and unchanged.

Assumptions and limitations: simple returns, 252 periods per year, static
weights, complete observations for weighted assets, and no fees, taxes,
slippage, cash flows, or rebalancing. Historical results are descriptive, not
forecasts or investment advice.
