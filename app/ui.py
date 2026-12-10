"""Shared pieces of the dashboard: cached loaders, chart styling, and the page context."""

from dataclasses import dataclass

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import dash_data as dd

REPO = "https://github.com/Amay-M-Nair/Sharpee"


@dataclass
class Context:
    """What every page reads: the controls' state and the returns for the chosen universe and period."""
    universe: str          # "150" (pre-registered primary) or "400"
    period: str
    cost: dd.Costs
    returns: pd.DataFrame
    available: list[str]   # strategies present in the returns
    main: list[str]        # the headline strategies among them


@st.cache_data
def returns_for(period, universe=dd.DEFAULT_UNIVERSE):
    return dd.load_returns(period, universe)


@st.cache_data
def signals_for(period, universe=dd.DEFAULT_UNIVERSE):
    return dd.load_signals(period, universe)


@st.cache_data
def significance_for(period, realistic=False, universe=dd.DEFAULT_UNIVERSE):
    return dd.load_significance(period, realistic, universe)


@st.cache_data
def rule_for(period, universe=dd.DEFAULT_UNIVERSE):
    return dd.learned_rule(dd.load_signals(period, universe))


def style(df: pd.DataFrame):
    fmt = {"net Sharpe": "{:+.2f}", "gross Sharpe": "{:+.2f}", "ann. return": "{:+.1%}", "ann. vol": "{:.1%}",
           "max drawdown": "{:.1%}", "turnover / day": "{:.1%}", "beta": "{:+.2f}"}
    return df.style.format({k: v for k, v in fmt.items() if k in df.columns})


def finish(fig: go.Figure, title: str, height: int = 360, yaxis: str = "", percent: bool = False,
           legend_below: bool = False, legend_rows: int = 1):
    """Shared dark styling. The legend sits under the title, or below the chart when subplot titles need the top.

    legend_rows reserves room above the plot for a legend that wraps (many series in a half-width column).
    """
    legend = (dict(orientation="h", yanchor="top", y=-0.06, xanchor="left", x=0) if legend_below
              else dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0))
    top = 60 if legend_below else 80 + 22 * (legend_rows - 1)
    fig.update_layout(title=title, yaxis_title=yaxis, height=height + top - 80, hovermode="x unified",
                      margin=dict(l=10, r=10, t=top, b=10), legend=legend,
                      plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)")
    fig.update_xaxes(gridcolor="#21262D", zerolinecolor="#21262D")
    fig.update_yaxes(gridcolor="#21262D", zerolinecolor="#21262D")
    if percent:
        fig.update_yaxes(tickformat=".0%")
    st.plotly_chart(fig)


def lines(series: dict, title: str, yaxis: str = "", hline=None, percent=False, height=360):
    fig = go.Figure()
    for key, s in series.items():
        fig.add_trace(go.Scatter(
            x=s.index, y=s.values, name=dd.NAMES[key], mode="lines",
            line=dict(color=dd.COLORS[key], width=2.6 if key in ("ou", "transformer") else 1.8,
                      dash="dash" if key == "transformer_nocost" else "dot" if key in dd.BASELINES else None)))
    if hline is not None:
        fig.add_hline(y=hline, line_width=1, line_color=dd.REFERENCE)
    finish(fig, title, height, yaxis, percent)
