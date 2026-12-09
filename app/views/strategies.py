"""Strategies: equity, drawdown, Sharpe against cost and by year, with a one-day delay toggle."""

import numpy as np
import plotly.graph_objects as go
import streamlit as st

import dash_data as dd
from ui import Context, finish, lines, style


def render(ctx: Context):
    cost, returns, available = ctx.cost, ctx.returns, ctx.available
    left, right = st.columns([3, 1], vertical_alignment="bottom")
    picks = left.multiselect("Strategies", available, default=[s for s in dd.DEFAULT if s in available],
                             format_func=dd.NAMES.get)
    delay = 1 if right.toggle("Trade one day late") else 0
    if not picks:
        st.info("Pick at least one strategy.")
        return
    nets = {s: dd.net_returns(returns, s, cost, delay) for s in picks}
    when = ", one day late" if delay else ""
    lines({s: dd.equity(r) for s, r in nets.items()}, f"Growth of 1, net of {cost.label}{when}", hline=1)
    lines({s: dd.drawdown(r) for s, r in nets.items()}, "Drawdown", percent=True, height=280)

    left, right = st.columns(2)
    with left:
        if cost.realistic:
            mults = np.arange(0, 3.01, 0.125)
            curve = dd.sharpe_vs_cost(returns, picks, [dd.Costs(realistic=True, spread_mult=m, borrow=cost.borrow)
                                                       for m in mults], delay, index=mults)
            x_now, x_title = cost.spread_mult, "spread tier multiplier"
            title = f"Net Sharpe vs spread, {cost.borrow:.1%} borrow"
        else:
            curve = dd.sharpe_vs_cost(returns, picks, range(0, 31), delay)
            x_now, x_title, title = cost.bps, "bps per unit traded", "Net Sharpe vs cost"
        fig = go.Figure([go.Scatter(x=curve.index, y=curve[dd.NAMES[s]], name=dd.NAMES[s], mode="lines",
                                    line=dict(color=dd.COLORS[s], width=2.4,
                                              dash="dot" if s in dd.BASELINES else None)) for s in picks])
        fig.add_vline(x=x_now, line_dash="dot", line_color=dd.REFERENCE)
        fig.add_hline(y=0, line_width=1, line_color=dd.REFERENCE)
        fig.update_xaxes(title=x_title)
        finish(fig, title, 340, legend_rows=2)
    with right:
        years = dd.sharpe_by_year(returns, picks, cost)
        fig = go.Figure([go.Bar(x=[str(y) for y in years.index], y=years[dd.NAMES[s]], name=dd.NAMES[s],
                                marker_color=dd.COLORS[s]) for s in picks])
        fig.add_hline(y=0, line_width=1, line_color=dd.REFERENCE)
        fig.update_layout(barmode="group")
        finish(fig, f"Net Sharpe by year, {cost.label}", 340, legend_rows=2)
    st.dataframe(style(dd.summary(returns, picks, cost, delay)))
