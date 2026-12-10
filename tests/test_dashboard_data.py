"""The dashboard recomputes results from small exported files; they must match the Phase 3 outputs."""

import numpy as np
import pandas as pd
import pytest

import dash_data as dd


UNIVERSES = list(dd.UNIVERSES)


@pytest.mark.parametrize("universe", UNIVERSES)
@pytest.mark.parametrize("period", ["test", "holdout"])
def test_dashboard_sharpes_match_phase3_results(period, universe):
    returns = dd.load_returns(period, universe)
    official = pd.read_csv(dd.phase3_dir(universe) / f"{period}_summary.csv")
    for row in official.itertuples():
        mine = dd.sharpe(dd.net_returns(returns, row.strategy, row.cost_bps, row.delay))
        assert abs(mine - row.sharpe) < 1e-3, (row.strategy, row.cost_bps, row.delay)


def test_net_returns_are_linear_in_cost():
    returns = dd.load_returns("test")
    r0, r5, r10 = (dd.net_returns(returns, "transformer", c) for c in (0, 5, 10))
    assert np.allclose(r5 - r0, (r10 - r0) / 2)


@pytest.mark.parametrize("universe", UNIVERSES)
def test_signals_cover_the_universe(universe):
    signals = dd.load_signals("test", universe)
    per_day = signals.groupby("date").size()
    n = int(universe)
    assert per_day.max() <= n and per_day.median() >= 0.95 * n
    assert set(signals["ou"].dropna().unique()) <= {-1.0, 0.0, 1.0}


@pytest.mark.parametrize("universe", UNIVERSES)
def test_verdict_line(universe):
    assert dd.verdict_line("test", universe=universe) == "no reliable edge after costs"


def test_primary_universe_is_shown_first():
    assert dd.DEFAULT_UNIVERSE == "150" and list(dd.UNIVERSES)[0] == "150"


@pytest.mark.parametrize("universe", UNIVERSES)
def test_learned_rule_reverts_moderate_moves(universe):
    rule = dd.learned_rule(dd.load_signals("test", universe))
    assert {"mlp", "temporal_cnn", "transformer"} <= set(rule.columns)
    # long when the residual fell (s < 0), short when it rose: a downward slope across the middle
    assert (rule.loc[-1.25] > 0).all() and (rule.loc[1.25] < 0).all()


@pytest.mark.parametrize("universe", UNIVERSES)
def test_attention_is_a_distribution_over_the_window(universe):
    att = dd.load_attention(universe)
    assert len(att) == 30 and att.index.max() == 0
    assert abs(att["moderate"].sum() - 1) < 1e-3 and abs(att["extreme"].sum() - 1) < 1e-3


@pytest.mark.parametrize("universe", UNIVERSES)
def test_power_table_matches_significance(universe):
    power, sig = dd.load_power("test", universe), dd.load_significance("test", universe=universe)
    row = power[(power["test"] == "Sharpe vs 0") & (power["strategy"] == "Transformer")].iloc[0]
    assert np.isclose(row["observed"], sig.loc["transformer", "net_sharpe"], atol=1e-6)
    assert (power["mde"] > 0).all()


@pytest.mark.parametrize("universe", UNIVERSES)
def test_realistic_costs_match_official_results(universe):
    """The app's linear realistic-cost formula reproduces the official realistic-cost backtest."""
    returns, sig = dd.load_returns("test", universe), dd.load_significance("test", True, universe)
    for s in ("ou", "transformer"):
        r = dd.net_returns(returns, s, dd.Costs(realistic=True))
        assert np.isclose(dd.sharpe(r), sig.loc[s, "net_sharpe"], atol=0.01)
