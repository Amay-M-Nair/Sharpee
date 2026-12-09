"""Overview: the question, the pre-registered verdict and the headline numbers."""

import streamlit as st

import dash_data as dd
from ui import REPO, Context, significance_for, style


def render(ctx: Context):
    period, cost, returns, main = ctx.period, ctx.cost, ctx.returns, ctx.main
    st.markdown("### Can deep learning beat a classic stat-arb rule after costs?")
    st.markdown(
        "Sharpee removes market and sector moves from the 400 most liquid S&P 500 stocks each day (chosen "
        "point-in-time, delisted names included) with rolling PCA, then bets that what is "
        "left (the residual) snaps back. A classic **Ornstein–Uhlenbeck (OU)** rule is compared with an MLP, a "
        "temporal CNN and a Transformer trained to maximize the **portfolio's Sharpe ratio after trading "
        "costs**, and with ridge and gradient-boosting baselines that forecast and then trade. Every portfolio "
        "is factor-hedged, and the rules for judging the result were committed "
        "before the test years were opened.")
    official = cost.realistic and cost.spread_mult == 1 and cost.borrow == 0.005
    sig = significance_for(period, official)
    st.warning(f"**Pre-registered verdict, {dd.PERIODS[period].lower()}: {dd.verdict_line(period)}.**",
               icon=":material/gavel:")
    if cost.realistic:
        st.info(f"**Under realistic costs: {dd.verdict_line(period, True)}.** Liquidity-tier spreads and a 0.5% "
                "borrow fee, rescored from the same saved model scores "
                f"([pre-registered]({REPO}/blob/main/docs/realistic_costs.md)).", icon=":material/payments:")

    table = dd.summary(returns, main, cost)
    c = st.columns(4)
    c[0].metric("Transformer net Sharpe", f"{table.loc['Transformer', 'net Sharpe']:+.2f}", border=True,
                help=f"Net of {cost.label}.")
    c[1].metric("OU net Sharpe", f"{table.loc['OU', 'net Sharpe']:+.2f}", border=True, help=f"Net of {cost.label}.")
    c[2].metric("PSR (needs 0.95)", f"{sig.loc['transformer', 'psr']:.2f}", border=True,
                help="Probability that the Transformer's true Sharpe is above zero, at 5 bps, allowing for "
                     "fat tails and sample length.")
    c[3].metric("DSR (needs 0.95)", f"{sig.loc['transformer', 'dsr']:.2f}", border=True,
                help="The same probability with the bar raised for the 15 configurations tried during tuning.")

    table.insert(1, "95% CI at " + ("realistic" if official else "5 bps"),
                 [f"{sig.loc[s, 'ci_low']:+.2f} to {sig.loc[s, 'ci_high']:+.2f}" for s in main])
    st.dataframe(style(table))
    ci_basis = "realistic costs" if official else "5 bps"
    st.caption(f"{dd.PERIODS[period]}, net of {cost.label}, neural models' 3 seeds combined. "
               f"Confidence intervals, PSR and DSR are stationary-bootstrap and official values at {ci_basis}.")

    comp = dd.load_neural_vs_baselines(period, official)
    if comp is not None:
        st.markdown("#### Does the neural part matter?")
        st.markdown(
            "Added after the main study, with its own rules committed before running: non-neural baselines on "
            "the same inputs, portfolio layer and costs. Transformer minus each baseline, net Sharpe at "
            f"{'realistic costs' if official else '5 bps'}, "
            "paired 95% interval:")
        st.markdown("\n".join(
            f"- **vs {dd.NAMES[b]}:** {r['diff']:+.2f} ({r['ci_low']:+.2f} to {r['ci_high']:+.2f})"
            for b, r in comp.iterrows()))
        st.markdown("**Training on after-cost Sharpe beats forecast-then-trade.** Gradient boosting and ridge "
                    "find as much raw signal as the networks or more, then lose it by rebuilding the book every "
                    "day. The Transformer's edge over them comes from its objective, not just its architecture.")

    st.markdown("#### What held up")
    st.markdown(
        "- **Training on after-cost Sharpe beats forecasting.** Gradient boosting has the highest gross Sharpe "
        "on 2020–2023 (1.05) but trades about 100% of the book per day and ends at −1.14 net; the Transformer "
        "trades about 17% and ends at +0.39.\n"
        "- **The networks hold up better than OU** when costs rise or execution is a day late: move the cost "
        "slider, switch to realistic costs, or turn on the one-day delay in *Strategies*. At 10 bps only the "
        "MLP and Transformer stay above zero, and only just.\n"
        "- **When the signal broke down in 2024–2025**, every strategy lost money and the networks did no better "
        "than OU (switch the period above).\n"
        "- **The networks learned a rule OU can't express:** revert moderate residual moves, follow extreme "
        "ones (see *Signal*).\n"
        "- **Same verdict on 150 stocks**, the pre-registered primary universe; its results, and the ablation "
        "of costs in the training loss, are in the README.")
