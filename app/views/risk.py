"""Risk: rolling beta, net exposure and turnover, the ongoing check that every book stays hedged."""

import streamlit as st

import dash_data as dd
from ui import Context, lines


def render(ctx: Context):
    cost, returns, available = ctx.cost, ctx.returns, ctx.available
    st.markdown("Every book is meant to be close to market-neutral: each bet is long a stock and short its "
                "factor exposure. These charts are the ongoing check.")
    market = returns["market.return"]
    shown = [s for s in dd.DEFAULT if s in available]
    lines({s: dd.rolling_beta(dd.net_returns(returns, s, cost), market) for s in shown},
          "Rolling 63-day beta to SPY", "beta", hline=0)
    left, right = st.columns(2)
    with left:
        lines({s: returns[f"{s}.net_exposure"] for s in shown}, "Net dollar exposure (share of the book)",
              hline=0, height=320)
    with right:
        lines({s: returns[f"{s}.turnover_d0"].rolling(21).mean() for s in shown},
              "Turnover, 21-day average", percent=True, height=320)
    st.info("Why this matters: during development, a position cap applied after hedging let a model quietly "
            "go long the market, 80–90% correlated with the S&P 500. The cap now acts before hedging, and a "
            "regression test checks that the capped book stays factor-neutral.", icon=":material/shield:")
