"""Signal: one stock's s-score with OU's trades and the models' scores, the learned rule, and attention."""

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

import dash_data as dd
from ui import Context, finish, rule_for, signals_for


def render(ctx: Context):
    period = ctx.period
    sigs = signals_for(period, ctx.universe)
    counts = sigs["ticker"].value_counts()
    tickers = sorted(counts[counts >= 60].index)
    ticker = st.selectbox("Stock", tickers, index=tickers.index("SBUX") if "SBUX" in tickers else 0)
    days = pd.Index(sorted(sigs["date"].unique()))
    d = sigs[sigs["ticker"] == ticker].set_index("date").reindex(days)

    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.55, 0.45], vertical_spacing=0.07,
                        subplot_titles=("OU s-score: how stretched the residual is",
                                        "Positions: OU (+1 long / −1 short) and model scores"))
    fig.add_trace(go.Scatter(x=d.index, y=d["s_score"], name="s-score", line=dict(color="#E6EDF3", width=1.3)),
                  row=1, col=1)
    for level, dash in [(1.25, "dash"), (-1.25, "dash"), (0.75, "dot"), (-0.5, "dot")]:
        fig.add_hline(y=level, line_dash=dash, line_color=dd.REFERENCE, line_width=1, row=1, col=1)
    fig.add_trace(go.Scatter(x=d.index, y=d["ou"], name="OU position",
                             line=dict(color=dd.COLORS["ou"], shape="hv", width=2.4)), row=2, col=1)
    for s in ["mlp", "temporal_cnn", "transformer"]:
        if s in d:
            fig.add_trace(go.Scatter(x=d.index, y=d[s], name=f"{dd.NAMES[s]} score",
                                     line=dict(color=dd.COLORS[s], width=1.4)), row=2, col=1)
    fig.update_yaxes(range=[-4, 4], row=1, col=1)  # a few fits give |s| near 10; drag to zoom out
    finish(fig, f"{ticker}, {dd.PERIODS[period].lower()}", 600, legend_below=True)
    st.caption("Dashed lines: OU enters a long below −1.25 or a short above +1.25. Dotted lines: it exits a "
               "long above −0.5 and a short below +0.75. Model scores are standardized across stocks each "
               "day and averaged over the 3 seeds; above 0 means the model leans long. Gaps are days the "
               f"stock was outside the {ctx.universe}-stock universe.")

    left, right = st.columns(2)
    with left:
        rule = rule_for(period, ctx.universe)
        fig = go.Figure([go.Scatter(x=rule.index, y=rule[s], name=dd.NAMES[s], mode="lines+markers",
                                    line=dict(color=dd.COLORS[s], width=2.4,
                                              dash="dot" if s in dd.BASELINES else None))
                         for s in rule.columns])
        fig.add_hline(y=0, line_width=1, line_color=dd.REFERENCE)
        fig.update_xaxes(title="OU s-score bucket")
        fig.update_layout(hovermode="closest")
        finish(fig, "Learned rule: mean model score by stretch", 360, "standardized score",
               legend_rows=-(-len(rule.columns) // 2))
        st.caption("Below about |s| = 2 the learned models bet on reversion (positive when the residual fell). "
                   "Beyond it they follow the move, which OU never does. Dotted lines are the non-neural "
                   "baselines. All stock-days, seeds averaged.")
    with right:
        att = dd.load_attention(ctx.universe)
        fig = go.Figure([go.Scatter(x=att.index, y=att[c], name=label, mode="lines+markers",
                                    line=dict(color=color, width=2.4))
                         for c, label, color in [("moderate", "moderate stretch, |s| < 2", "#58A6FF"),
                                                 ("extreme", "extreme stretch, |s| ≥ 2", "#F2CC60")]])
        fig.add_hline(y=1 / len(att), line_dash="dot", line_color=dd.REFERENCE)
        fig.update_xaxes(title="day in the window (0 = decision day)")
        fig.update_layout(hovermode="closest")
        finish(fig, "Transformer attention by day", 360, "attention received")
        peak = int(att["moderate"].loc[-20:-6].idxmax())   # the bump between the recent days and the far past
        st.caption(f"Last layer, test years, seed 0. Mostly the last few days, plus a smaller peak about {-peak} "
                   "days back, roughly one reversion half-life. The dotted line is uniform attention.")
