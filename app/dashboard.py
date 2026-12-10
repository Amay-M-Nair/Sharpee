"""Sharpee dashboard: explore the research results.

    streamlit run app/dashboard.py

Reads only the small files in reports/ (see `sharpee export-dashboard`); no
model runs here. Pages sit in a top navigation bar, one module each in views/;
the universe, period and cost controls under it apply to every page and reach
the pages as a ui.Context. The 150-stock universe, the pre-registered primary,
is shown first; the 400-stock robustness run is one click away.
"""

import streamlit as st

import dash_data as dd
import ui
from views import integrity, overview, risk, signal, strategies

st.set_page_config(page_title="Sharpee", page_icon=":material/monitoring:", layout="wide")

ctx: ui.Context | None = None   # set below, before the chosen page runs


def page(view, title: str, icon: str, url_path: str, default: bool = False) -> st.Page:
    def show():
        view.render(ctx)
    return st.Page(show, title=title, icon=icon, url_path=url_path, default=default)


nav = st.navigation([
    page(overview, "Overview", ":material/dashboard:", "overview", default=True),
    page(strategies, "Strategies", ":material/show_chart:", "strategies"),
    page(risk, "Risk", ":material/balance:", "risk"),
    page(signal, "Signal", ":material/insights:", "signal"),
    page(integrity, "Integrity", ":material/verified:", "integrity"),
], position="top")

head, universe_col, period_col, model_col, cost_col = st.columns([1.4, 1.3, 1.9, 1.3, 2.0],
                                                                vertical_alignment="center")
head.markdown("## Sharpee")
head.caption("Cost-aware deep learning for statistical arbitrage")
universe = universe_col.segmented_control(
    "Universe", list(dd.UNIVERSES), default=dd.DEFAULT_UNIVERSE, key="universe", format_func=lambda u: f"{u} stocks",
    help="150 stocks is the pre-registered primary universe. 400 stocks is the robustness check: same frozen "
         "settings, retrained on a wider universe.") or dd.DEFAULT_UNIVERSE
period = period_col.segmented_control("Period", list(dd.PERIODS), default="test", key="period",
                                      format_func=lambda p: "2020–23 test" if p == "test" else "2024–25 holdout")
period = period or "test"
model = model_col.segmented_control(
    "Costs", ["flat", "realistic"], default="flat", key="cost_model", format_func=str.capitalize,
    help="Flat: the same cost on every trade (the pre-registered 5 bps). Realistic: each stock's cost depends on "
         "its liquidity (3–10 bps by dollar-volume tier) and shorts pay a borrow fee.") or "flat"
if model == "flat":
    cost = dd.Costs(bps=cost_col.slider(
        "Cost per unit traded (bps)", 0, 30, 5, key="cost",
        help="Costs are linear in traded notional, so every number is recomputed exactly: "
             "net = gross − cost × turnover."))
else:
    mult_col, borrow_col = cost_col.columns([1.4, 1])
    cost = dd.Costs(realistic=True,
                    spread_mult=mult_col.slider("Spread tiers ×", 0.0, 3.0, 1.0, 0.25, key="spread_mult",
                                                help="Scales every tier: 1 = realistic, 2 = stress."),
                    borrow=borrow_col.selectbox("Borrow, per year", [0.0, 0.005, 0.02], index=1, key="borrow",
                                                format_func=lambda b: f"{b:.1%}"))
st.divider()

returns = ui.returns_for(period, universe)
available = dd.strategies_in(returns)
ctx = ui.Context(universe=universe, period=period, cost=cost, returns=returns, available=available,
                 main=[s for s in dd.MAIN if s in available])

nav.run()

st.divider()
st.caption(f"[Code, notebooks, research report and write-up on GitHub]({ui.REPO}) · "
           "Research and educational project; not investment advice.")
