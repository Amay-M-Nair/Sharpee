"""Integrity: the pre-registration, every configuration tried, the ablation, the power analysis, the bugs caught."""

from statistics import NormalDist

import numpy as np
import plotly.graph_objects as go
import streamlit as st

import dash_data as dd
from ui import REPO, Context, finish, style

EULER_GAMMA = 0.5772156649015329


def luck(trial_sharpes):
    """Expected best annualized Sharpe among this many configurations if none had any skill."""
    daily, n, z = trial_sharpes / np.sqrt(252), len(trial_sharpes), NormalDist()
    return daily.std() * ((1 - EULER_GAMMA) * z.inv_cdf(1 - 1 / n)
                          + EULER_GAMMA * z.inv_cdf(1 - 1 / (n * np.e))) * np.sqrt(252)


def render(ctx: Context):
    period, cost, returns, available = ctx.period, ctx.cost, ctx.returns, ctx.available
    st.markdown("#### Rules fixed before the test")
    st.markdown(f"The primary candidate, metric and pass/fail rules were written in "
                f"[`docs/phase3_protocol.md`]({REPO}/blob/main/docs/phase3_protocol.md) and pushed to GitHub "
                "before any test-year model result existed, so they couldn't be adjusted after seeing results.")

    st.markdown("#### Every configuration tried")
    t = dd.load_trials(ctx.universe)
    t["strategy"] = t["model"].map(dd.NAMES)
    fig = go.Figure(go.Bar(x=t["val_sharpe"], y=t["strategy"] + ": " + t["config"], orientation="h",
                           marker_color=t["model"].map(dd.COLORS)))
    fig.add_vline(x=0, line_width=1, line_color=dd.REFERENCE)
    fig.update_yaxes(autorange="reversed")
    fig.update_layout(hovermode="closest")
    finish(fig, "Validation net Sharpe (2018–2019) of all 15 configurations", 460)

    original = t[~t["model"].isin(dd.BASELINES)]
    st.markdown(f"With the original {len(original)} configurations, the best one would reach an annualized "
                f"Sharpe of about **{luck(original['val_sharpe']):.2f} by luck alone**. The Deflated Sharpe Ratio "
                "requires a result to clear that bar, which is why it's stricter than the plain probability of "
                "a positive Sharpe.")
    if len(original) < len(t):
        st.caption(f"The baselines added later bring the log to {len(t)} configurations (luck bar about "
                   f"{luck(t['val_sharpe']):.2f}); their DSR uses all {len(t)}, while the original models keep "
                   f"the pre-registered {len(original)}.")

    st.markdown("#### Ablation: costs in the training loss")
    pair = [s for s in ["transformer", "transformer_nocost"] if s in available]
    if len(pair) == 2:
        st.dataframe(style(dd.summary(returns, pair, cost)))
        st.caption("Same architecture, settings, seeds and folds; the only change is whether the 5 bps cost is "
                   "inside the training loss. On 2020–2023 the cost-trained version was better in every seed.")
    else:
        st.caption("This ablation was run on the 150-stock universe only: trained without costs, the "
                   "Transformer did worse in all 3 seeds on 2020–2023 (−0.08 vs +0.17 net) and traded about "
                   "50% more. Switch the universe to 150 stocks to see it.")

    comp = dd.load_neural_vs_baselines(period, universe=ctx.universe)
    if comp is not None:
        st.markdown("#### Amendment: does the neural part matter?")
        st.markdown(f"Committed in [`docs/phase3_amendment_baselines.md`]({REPO}/blob/main/docs/"
                    "phase3_amendment_baselines.md) before the baselines saw the test years. Rule 4: the "
                    "Transformer beats gradient boosting, which needs the paired 95% interval above zero. Ridge "
                    "is reported alongside. (A linear control in the original amendment was later removed; see "
                    "the amendment's deviation note.)")
        st.dataframe(comp.rename(index=dd.NAMES).rename(columns={
            "diff": "Transformer minus baseline", "ci_low": "95% CI low", "ci_high": "95% CI high"})
            .style.format("{:+.2f}"))

    st.markdown("#### What could this test detect?")
    pw = dd.load_power(period, ctx.universe)
    years = pw["years"].iloc[0]
    label = pw["test"].str.replace("Transformer minus", "Transformer − ", regex=False)
    label = (label.where(pw["test"] != "Sharpe vs 0", "") + pw["strategy"]
             + np.where(pw["test"] == "Sharpe vs 0", " vs 0", ""))
    keys = pw["strategy"].map({v: k for k, v in dd.NAMES.items()})
    fig = go.Figure([
        go.Bar(y=label, x=2 * pw["mde"], base=-pw["mde"], orientation="h", name="Too small to detect reliably",
               marker_color="rgba(110,118,129,0.35)", hovertemplate="±%{customdata:.2f}<extra></extra>",
               customdata=pw["mde"]),
        go.Scatter(y=label, x=pw["observed"], mode="markers", name="Observed",
                   marker=dict(size=11, color=[dd.COLORS["transformer"] if t != "Sharpe vs 0" else dd.COLORS[k]
                                               for t, k in zip(pw["test"], keys, strict=True)],
                               line=dict(width=1, color="#0D1117")),
                   hovertemplate="%{x:+.2f}<extra></extra>")])
    fig.add_vline(x=0, line_width=1, line_color=dd.REFERENCE)
    fig.update_yaxes(autorange="reversed")
    fig.update_layout(hovermode="closest")
    finish(fig, f"Observed Sharpe and Sharpe differences vs what {years:.0f} years can detect (net of 5 bps)",
           480, legend_below=True)
    gap = pw[(pw["test"] != "Sharpe vs 0") & (pw["strategy"] == "OU")].iloc[0]
    tr = pw[(pw["test"] == "Sharpe vs 0") & (pw["strategy"] == "Transformer")].iloc[0]
    st.markdown(
        f"The grey band is the **minimum detectable effect** at 80% power: with {years:.0f} years of data, a true "
        f"effect inside it is more likely missed than found. The Transformer's Sharpe needs to be about "
        f"**{tr['mde']:.2f}** to be reliably told apart from zero, and its gap with OU about **{gap['mde']:.2f}**; "
        f"the observed values are {tr['observed']:+.2f} and {gap['observed']:+.2f}. So \"no reliable edge\" means "
        "too small for this sample to see, not proven zero, and more years barely help, because the standard "
        "error shrinks only with the square root of the sample length.")
    st.caption("One-sided 5% test against zero (the PSR rule), two-sided 5% for differences (the paired-interval "
               "rules). Standard errors come from the same stationary bootstrap as the confidence intervals. The "
               "networks are 95–98% correlated with each other, which is why their mutual comparisons have much "
               "narrower bands. Computed at the pre-registered 5 bps, so the cost slider doesn't change it.")

    st.markdown("#### What the checks caught")
    with st.expander("NaN training blocks"):
        st.markdown("Random cut points occasionally produced a 1-day training block, whose Sharpe is undefined, "
                    "and the NaN silently poisoned the weights. The synthetic sanity check flagged it because "
                    "every network scored exactly 0.")
    with st.expander("A cap that broke the hedge"):
        st.markdown("The 2% cap was first applied to stock weights after hedging. It cut a stock's leg but kept "
                    "its hedge legs, and a model learned to use this to go long the market. The cap now acts on "
                    "each bet before hedging, with a regression test.")
    with st.expander("Models collapsing to one bet"):
        st.markdown("Without centering, a constant model output was an equal-weight bet on every residual, and "
                    "the networks collapsed onto it. Model scores are centered, so a constant output holds "
                    "nothing.")
    st.markdown("Every bad run is archived and excluded from the trial log. The repository's automated tests "
                "include a look-ahead test that scrambles future prices and checks nothing earlier changes.")
