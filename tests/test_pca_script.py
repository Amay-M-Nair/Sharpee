import numpy as np
import pandas as pd
import pytest
from conftest import load

from sharpee.registry import all_runs
from sharpee.validation.calendar import sessions

script = load("pca")
DAYS = sessions(pd.Timestamp("2015-10-01"), pd.Timestamp("2018-12-31"))
STOCKS = [f"S{n:03}" for n in range(199)] + ["SPY"]


@pytest.mark.parametrize("count", [3, 8])
def test_the_rule_finds_the_planted_number_of_factors(count):
    """200 stocks with factors that never change. Each month, ten of the 100 in the PCA are replaced."""
    random = np.random.default_rng(1)
    size = np.sqrt([0.36, *np.linspace(0.045, 0.025, count - 1)])
    loadings = random.normal([1] + [0] * (count - 1), [0.25] + [1] * (count - 1), (200, count))
    loadings[-1], noise = np.eye(count)[0], np.full(200, 0.6)
    noise[-1] = 0.05                                                    # SPY is nearly the first factor itself
    moves = random.normal(size=(len(DAYS), count)) * size @ loadings.T + random.normal(size=(len(DAYS), 200)) * noise
    returns = pd.DataFrame(moves * random.uniform(0.01, 0.03, 200), DAYS, STOCKS)
    days = DAYS[DAYS >= "2017-11-01"]
    inside, chosen = random.permutation(199)[:100], pd.DataFrame(False, days, STOCKS)
    for _, month in chosen.groupby(days.to_period("M")):
        new = random.choice(np.setdiff1d(np.arange(199), inside), 10, replace=False)
        inside = np.r_[random.permutation(inside)[10:], new]
        chosen.loc[month.index, chosen.columns[inside]] = True
    script.FIRST, script.LATER, script.LAST = days[0], days[days >= "2017-12-01"][0], days[-1]
    chosen = {**dict.fromkeys(script.CHANGES, chosen), "60 stocks": chosen & (chosen.cumsum(axis=1) <= 60)}
    found = script.compare(returns, chosen, pd.DataFrame(True, DAYS, STOCKS).assign(SPY=False))
    result, right = script.decide(found), found[f"{count} factors"]
    assert result["order"][0] == result["chosen"] == f"{count} factors" and result["gains"]["5 factors"] == 0
    assert right["overlap"] > 0.97 and right["lowest_overlap"] > 0.95 and right["market"] < 0.1
    assert abs(right["autocorrelation"]) < 0.03 and right["behind"][0] > 80
    if count == 3:                          # useless factors only seem to explain the stocks that they are made from
        many = found["10 factors"]
        assert many["explained"] < right["explained"] and many["explained_inside"] > right["explained_inside"] + 0.02
        assert many["overlap"] < 0.9
    text = script.report("clean-1", {"settings": found, **result, "coverage": {"2018": 0.9999}})
    assert all(f"| {name} |" in text for name in script.CHANGES) and "99.99% in 2018" in text and "| nan |" not in text
    assert text.startswith(f"# Which PCA setting?\n\n**{count} factors.**") and text.count("```mermaid") == 2


def test_the_settings_are_those_that_the_run_chose():
    chosen = [run.metrics["chosen"] for run in all_runs() if run.start["model"] == "pca" and run.metrics][-1]
    right = script.setting(**script.CHANGES[chosen])
    assert (script.SETTINGS.pca, script.SETTINGS.data) == (right.pca, right.data)


def test_explained_variance_worked_out_by_hand():
    days = DAYS[DAYS.to_period("M").isin(pd.PeriodIndex(["2018-01", "2018-02"], freq="M"))]
    first = days.to_period("M") == "2018-01"
    returns = pd.DataFrame({"A": np.resize([1.0, -1.0], len(days)), "B": np.resize([50.0, -50.0], len(days))}, days)
    left = returns.mul(np.where(first, 0.5, 1), axis=0).assign(B=returns["B"] / 2)
    who = pd.DataFrame(True, days, ["A", "B"])
    # In January, a quarter of the variance is left in both, and in February in one of the two
    assert script.explained(returns, left, who) == pytest.approx((0.75 + 0.375) / 2, abs=1e-3)
    assert script.explained(returns, left, who.assign(A=False)) == pytest.approx(0.75)


def result(explained: float, overlap: float = 0.98, market: float = 0.05) -> dict:
    return {"explained": explained, "overlap": overlap, "market": market}


def test_what_each_change_has_to_bring():
    found = {name: result(0.40) for name in script.CHANGES}
    assert script.decide(found)["gains"] == pytest.approx(
        {"5 factors": 0, "3 factors": 2, "8 factors": -3, "10 factors": -5, "60 stocks": -1, "covariance": -1,
         "shrinkage": -1, "252 days": 0, "504 days": -1})
    found |= {"3 factors": result(0.375), "8 factors": result(0.44), "504 days": result(0.4205)}
    assert script.decide(found) | {"gains": 0} == {"gains": 0, "order": ["504 days", "8 factors", "5 factors"],
                                                   "chosen": "504 days"}


def test_at_most_three_settings_are_tried_at_the_gate():
    found = {name: result(0.40) for name in script.CHANGES} | {"60 stocks": result(0.42)}
    order = ["3 factors", "60 stocks", "5 factors"]
    for failing, chosen in enumerate(["3 factors", "60 stocks", "5 factors", "5 factors"]):
        now = found | {name: result(found[name]["explained"], overlap=0.9) for name in order[:failing]}
        assert script.decide(now)["order"] == order and script.decide(now)["chosen"] == chosen
    assert script.decide(found | {"3 factors": result(0.40, market=0.1)})["chosen"] == "60 stocks"
