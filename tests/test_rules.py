"""The pre-registered rules: boundary cases, every verdict branch, and the committed verdict documents."""

import pandas as pd
import pytest

from sharpee.config import ROOT, load_config
from sharpee.evaluation.rules import (amendment_markdown, beats_baseline, describe_costs, excludes_zero, judge,
                                      verdict_markdown)


def test_interval_must_lie_strictly_on_one_side_of_zero():
    assert excludes_zero(0.01, 1.0) and excludes_zero(-1.0, -0.01)
    assert not excludes_zero(0.0, 1.0)      # touching zero is not excluding it
    assert not excludes_zero(-1.0, 0.0)
    assert not excludes_zero(-0.5, 0.5)


def test_rule4_needs_the_lower_bound_above_zero():
    assert beats_baseline(0.01)
    assert not beats_baseline(0.0)
    assert not beats_baseline(-0.3)


def test_bars_are_inclusive():
    v = judge(psr=0.95, dsr=0.95, diff_vs_ou=0.5, diff_ci_low=0.1, diff_ci_high=0.9)
    assert v.rule1 and v.rule2 and v.rule3
    v = judge(psr=0.9499, dsr=0.9499, diff_vs_ou=0.5, diff_ci_low=0.1, diff_ci_high=0.9)
    assert not v.rule1 and not v.rule2


@pytest.mark.parametrize("psr, dsr, diff, lo, hi, expected", [
    (0.99, 0.99, 0.5, 0.1, 0.9, "beats OU after costs and survives multiple testing"),
    (0.99, 0.50, 0.5, 0.1, 0.9, "beats OU after costs"),
    (0.99, 0.99, 0.1, -0.4, 0.6, "positive after costs, but not distinguishable from OU"),
    # significantly *worse* than OU but still positive: rule 3 passes, the verdict must not say "beats"
    (0.99, 0.99, -0.5, -0.9, -0.1, "positive after costs, but not distinguishable from OU"),
    (0.60, 0.20, 0.5, 0.1, 0.9, "better than OU, but no reliable positive edge"),
    (0.60, 0.20, -0.5, -0.9, -0.1, "no reliable edge after costs"),
    (0.64, 0.24, 0.03, -0.84, 0.98, "no reliable edge after costs"),   # the actual 2020-2023 result
])
def test_every_verdict_branch(psr, dsr, diff, lo, hi, expected):
    assert judge(psr, dsr, diff, lo, hi).text == expected


RESULTS = [(universe, period, costs)
           for universe in ("", "n400")
           for period in ("test", "holdout")
           for costs in ("flat", "realistic")]


def _phase3(universe: str, costs: str):
    d = ROOT / "reports" / (universe or ".") / "phase3"
    return d / "realistic" if costs == "realistic" else d


@pytest.mark.parametrize("universe, period, costs", RESULTS)
def test_committed_verdicts_follow_from_their_inputs(universe, period, costs):
    """Regenerating each verdict and amendment from its committed significance tables reproduces it exactly."""
    cfg = load_config("experiment")
    years = cfg["holdout_years"] if period == "holdout" else cfg["test_years"]
    text = describe_costs(cfg, costs)
    d = _phase3(universe, costs)

    sig = pd.read_csv(d / f"{period}_significance.csv").set_index("strategy")
    p = sig.loc["transformer"]
    got = verdict_markdown(p, period, years, text, int(p["n_trials"]))
    assert got == (d / f"{period}_verdict.md").read_text(encoding="utf-8")

    comp = pd.read_csv(d / f"{period}_neural_vs_baselines.csv").set_index("baseline")
    got = amendment_markdown(comp, period, years, text)
    assert got == (d / f"{period}_amendment.md").read_text(encoding="utf-8")
