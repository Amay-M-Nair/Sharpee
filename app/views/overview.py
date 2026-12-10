"""Overview: the question, the pre-registered verdict and the headline numbers."""

import streamlit as st

import dash_data as dd
from ui import REPO, Context, returns_for, significance_for, style

UNIVERSE_NOTE = {"150": "the pre-registered primary universe",
                 "400": f"the [robustness check]({REPO}/blob/main/docs/robustness_universe_400.md), "
                        "same frozen settings on a wider universe"}


def _names(keys) -> str:
    names = [dd.NAMES[k] for k in keys]
    return ", ".join(names[:-1]) + " and " + names[-1] if len(names) > 1 else names[0]


def held_up(universe: str) -> str:
    """The 'What held up' bullets, computed from this universe's results so they stay true for either."""
    flat = dd.Costs(bps=5)
    test = returns_for("test", universe)
    t = dd.summary(test, ["gbm", "transformer"], flat)
    gbm, tr = t.loc[dd.NAMES["gbm"]], t.loc[dd.NAMES["transformer"]]
    survivors = [s for s in dd.MAIN if s in dd.strategies_in(test) and dd.sharpe(dd.net_returns(test, s, 10)) > 0]
    def sr(strategy, bps, delay):
        return dd.sharpe(dd.net_returns(test, strategy, bps, delay))

    tougher = sr("transformer", 10, 0) > sr("ou", 10, 0) and sr("transformer", 5, 1) > sr("ou", 5, 1)
    at10 = (f"At 10 bps only {_names(survivors)} stay{'s' if len(survivors) == 1 else ''} above zero"
            if survivors else "At 10 bps no strategy stays above zero")
    hold = returns_for("holdout", universe)
    all_lost = all(dd.sharpe(dd.net_returns(hold, s, flat)) < 0 for s in dd.MAIN if s in dd.strategies_in(hold))
    ou_gap = significance_for("holdout", False, universe).loc["transformer"]
    other = next(u for u in dd.UNIVERSES if u != universe)
    same = all(dd.verdict_line(p, False, universe) == dd.verdict_line(p, False, other) for p in dd.PERIODS)
    return "\n".join([
        f"- **Training on after-cost Sharpe beats forecasting.** Gradient boosting has a gross Sharpe of "
        f"{gbm['gross Sharpe']:.2f} on 2020–2023, ahead of the Transformer's {tr['gross Sharpe']:.2f}, but trades "
        f"about {gbm['turnover / day']:.0%} of the book per day and ends at {gbm['net Sharpe']:+.2f} net; the "
        f"Transformer trades about {tr['turnover / day']:.0%} and ends at {tr['net Sharpe']:+.2f}.",
        f"- **The Transformer {'holds up better than OU' if tougher else 'does not hold up better than OU'} when "
        f"costs rise or execution is a day late:** at 10 bps it is at {sr('transformer', 10, 0):+.2f} against "
        f"OU's {sr('ou', 10, 0):+.2f}, and with a one-day delay at {sr('transformer', 5, 1):+.2f} against "
        f"{sr('ou', 5, 1):+.2f}. {at10}. Move the cost slider, switch to realistic costs, or turn on the delay "
        "in *Strategies*.",
        f"- **When the signal broke down in 2024–2025**, {'every strategy lost money' if all_lost else 'returns fell'};"
        f" the Transformer minus OU was {ou_gap['diff_vs_ou']:+.2f} (95% CI {ou_gap['diff_ci_low']:+.2f} to "
        f"{ou_gap['diff_ci_high']:+.2f}), not distinguishable from zero (switch the period above).",
        "- **The networks learned a rule OU can't express:** revert moderate residual moves, follow extreme "
        "ones (see *Signal*).",
        f"- **{'Same verdict' if same else 'A different verdict'} on {other} stocks**, "
        f"{UNIVERSE_NOTE[other].split(',')[0]}: switch the universe above.",
    ])


def render(ctx: Context):
    period, cost, returns, main, universe = ctx.period, ctx.cost, ctx.returns, ctx.main, ctx.universe
    st.markdown("### Can deep learning beat a classic stat-arb rule after costs?")
    st.markdown(
        f"Sharpee removes market and sector moves from the {universe} most liquid S&P 500 stocks each day (chosen "
        "point-in-time, delisted names included) with rolling PCA, then bets that what is "
        "left (the residual) snaps back. A classic **Ornstein–Uhlenbeck (OU)** rule is compared with an MLP, a "
        "temporal CNN and a Transformer trained to maximize the **portfolio's Sharpe ratio after trading "
        "costs**, and with ridge and gradient-boosting baselines that forecast and then trade. Every portfolio "
        "is factor-hedged, and the rules for judging the result were committed "
        f"before the test years were opened. Showing **{universe} stocks**, {UNIVERSE_NOTE[universe]}.")
    official = cost.realistic and cost.spread_mult == 1 and cost.borrow == 0.005
    sig = significance_for(period, official, universe)
    st.warning(f"**Pre-registered verdict, {universe} stocks, {dd.PERIODS[period].lower()}: "
               f"{dd.verdict_line(period, False, universe)}.**",
               icon=":material/gavel:")
    if cost.realistic:
        st.info(f"**Under realistic costs: {dd.verdict_line(period, True, universe)}.** Liquidity-tier spreads "
                "and a 0.5% borrow fee, rescored from the same saved model scores "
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
    st.caption(f"{universe} stocks, {dd.PERIODS[period]}, net of {cost.label}, neural models' 3 seeds combined. "
               f"Confidence intervals, PSR and DSR are stationary-bootstrap and official values at {ci_basis}.")

    comp = dd.load_neural_vs_baselines(period, official, universe)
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
    st.markdown(held_up(universe))
