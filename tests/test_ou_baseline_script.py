import re
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
from conftest import load
from test_mean_reversion_script import Here
from test_whole_chain import DAYS, SETTINGS, invented, market

from sharpee.backtesting.engine import backtest
from sharpee.config import ROOT
from sharpee.gates import engine
from sharpee.registry import open_run

script = load("ou_baseline")
FIRST, LAST = pd.Timestamp("2018-01-02"), pd.Timestamp("2018-06-29")        # the invented prices go on until August
OPEN = pd.Timestamp("2017-11-01")


@pytest.fixture(autouse=True)
def small(monkeypatch):
    monkeypatch.setattr(script, "ProcessPoolExecutor", Here)
    monkeypatch.setattr(script, "SETTINGS", SETTINGS)
    monkeypatch.setattr(script, "TESTS", replace(script.TESTS, random_books=6, bootstrap_samples=1000))
    monkeypatch.setattr(script, "FIRST", FIRST)
    monkeypatch.setattr(script, "OPEN", OPEN)
    monkeypatch.setattr(script, "LAST", LAST)
    monkeypatch.setattr(script, "coverage", lambda prices, _: pd.Series({2017: 0.9999, 2018: 1.0}))


@pytest.fixture
def data() -> tuple[pd.DataFrame, pd.DataFrame]:
    prices, actions = invented()
    level = 100 + np.random.default_rng(3).normal(size=(len(DAYS), 2)).cumsum(axis=0)
    spy = pd.DataFrame(level, columns=["open", "close"]).assign(security="SPY", date=DAYS, volume=1e6)
    return pd.concat([prices, spy], ignore_index=True), actions


def test_the_numbers_are_those_of_the_engine_and_no_later_price_is_read(data):
    (prices, actions), random = data, np.random.default_rng(0)
    found, later = script.measure(prices, actions), prices["date"] > LAST
    prices.loc[later, ["open", "close", "volume"]] *= random.uniform(0.1, 9, (later.sum(), 3))
    assert later.sum() > 1000 and script.measure(prices, actions) == found

    # The same with the parts of the whole chain. Only the small book begins with other places if it begins in January
    whole = market()
    book = whole.weights["full"].loc[FIRST:LAST]
    again = backtest(book, whole.ready.openings, SETTINGS.costs.base)
    days, mine = found["ou"]["full"]["base"]["days"], found["ou"]["full"]["base"]
    assert days == len(book) - 2 and mine["earned"] == pytest.approx(252 * again.earned.iloc[:days].mean())
    assert mine["net"] == pytest.approx(mine["earned"] - sum(mine["costs"].values()), abs=1e-15)
    assert mine["costs"] == pytest.approx((252 * again.costs.iloc[:days].mean()).to_dict())
    assert found["ou"]["full"]["late"]["days"] == days - 1 and len(found["money"]["small"]["base"]) == 6
    assert found["money"]["full"]["base"][-1] == pytest.approx(100 * (1 + again.net.iloc[:days]).prod(), abs=0.01)
    assert [*mine["years"]] == ["2018"] and mine["years"]["2018"]["net"] == pytest.approx(mine["net"])
    longer = found["open_years"]["ou"]["full"]
    again = backtest(whole.weights["full"].loc[OPEN:LAST], whole.ready.openings, SETTINGS.costs.base)
    early = again.net[again.net.index.year == 2017]
    assert longer["days"] == days + len(early) and longer["years"]["2017"]["net"] == pytest.approx(252 * early.mean())
    assert found["open_years"]["random"]["small"]["earned"] != found["random"]["small"]["earned"]


def test_random_books_are_traded_like_those_of_ou_and_prefer_no_side():
    whole = market()
    script.share(whole.ready, FIRST)
    drawn = [script.random_books(number) for number in range(3)]
    assert drawn[0] != drawn[1] and drawn[0] == script.random_books(0)
    assert all(book[name]["net"] < book[name]["earned"] - 0.01 for book in drawn for name in ("full", "small"))
    counts = []

    def count(wanted, strength, *_):
        counts.append([(wanted > 0).sum().sum(), (wanted < 0).sum().sum()])
        return {}
    script.both_books, real = count, script.both_books
    try:
        for number in range(12):
            script.random_books(number)
    finally:
        script.both_books = real
    longs, shorts = np.sum(counts, axis=0)
    held = (script.signals(whole.ready.left, whole.ready.chosen, SETTINGS)[0] != 0).sum().sum()
    assert longs / shorts == pytest.approx(1, abs=0.08) and (longs + shorts) / 12 == pytest.approx(held, rel=0.15)


def test_the_report_says_what_was_found(data):
    found = script.measure(*data) | {"tests": {"passed": 40, "failed": 0}}
    text = script.report("clean-1", found)
    assert not re.search(r"\bnan\b", text) and "| Every engine test passes | 40 of 40 pass | Yes |" in text
    assert text.count("| **Left after costs** |") == 1 and "| `severe` |" in text and "99.99% in 2017" in text
    assert "| From November 2017 | 2018 | In an average year |" in text and "6 random portfolios of these years" in text
    small = found["ou"]["small"]["base"]
    for sharpe, words in (([1, 0.1, 2], "OU earned money"), ([-1, -2, -0.1], "OU lost money"),
                          ([0.5, -1, 2], "the result of OU cannot be told from chance")):
        small["sharpe"] = sharpe
        assert words in script.in_words(found)
    small |= {"earned": 0.02, "net": -0.021, "traded_a_day": 0.5, "costs": {"borrowing": 0.0074, "financing": 0.0}}
    assert script.even_at(small) == "1.0 bps" and script.even_at(small | {"earned": 0.007}) == "none"
    assert script.better_than(0.02, [0.01, 0.03, -0.01]) == "2 of 3"
    assert "earned 2.0% a year before" in script.in_words(found) and "2.1% a year were lost" in script.in_words(found)


def test_the_engine_tests_are_counted(monkeypatch):
    monkeypatch.setattr(script, "ENGINE_TESTS", ["tests/test_metrics.py"])
    assert script.engine_tests() == {"passed": 3, "failed": 0}
    monkeypatch.setattr(script, "ENGINE_TESTS", ["tests/no_such_file.py"])
    counted = script.engine_tests()
    assert counted["failed"] == 1 and not engine({"tests": counted, "random": {"small": {"earned": [-1.0, 1.0]}}},
                                                 SETTINGS.gates)[0].passed


def test_the_page_is_what_the_program_makes_of_its_run():
    page = (ROOT / "reports" / "ou_baseline.md").read_text(encoding="utf-8")
    run = open_run(int(re.search(r"\*Run (\d{4}),", page)[1]))
    assert page.startswith(load("ou_baseline").report(run.start["dataset"], run.metrics))
