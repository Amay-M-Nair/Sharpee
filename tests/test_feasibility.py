"""The feasibility test (1.2) notices faults planted in an invented source, and never takes a failure for an answer."""

import importlib.util
import re
import sys
from datetime import date

import numpy as np
import pandas as pd
import pytest

from sharpee.config import ROOT
from sharpee.ingestion import Download, MissingKey, NoData, Provider, ProviderError
from sharpee.ingestion.provider import PRICES, problems
from sharpee.registry import open_run
from sharpee.validation.calendar import sessions


def load(script: str):
    spec = importlib.util.spec_from_file_location(script, ROOT / "scripts" / f"{script}.py")
    module = sys.modules[script] = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


feasibility = load("feasibility")
SPLIT_DAY = date(2016, 9, 1)
STOCK = feasibility.Stock("ABC", "Invented", "nowhere", (date(2016, 6, 30), 50.0), 3, {SPLIT_DAY: 2.0}, "takeover",
                          last=date(2016, 12, 30))


def invented(split_adjusted: bool) -> Download:
    """STOCK's only year, from a source without a fault: three dividends, a split and a known price."""
    days = sessions(date(2016, 1, 4), STOCK.last)
    growth = 1 + np.random.default_rng(0).normal(0, 0.01, len(days))
    paid, split = pd.Series(0.0, days), pd.Series(1.0, days)
    paid.iloc[[40, 100, 200]], split[pd.Timestamp(SPLIT_DAY)] = 0.5, 2.0
    close = [100.0]
    for i in range(1, len(days)):
        close.append((close[-1] - paid.iloc[i]) * growth[i] / split.iloc[i])
    close = pd.Series(close, days)
    scale = pd.Series(STOCK.close[1] / close[pd.Timestamp(STOCK.close[0])], days)
    if split_adjusted:
        scale[days < pd.Timestamp(SPLIT_DAY)] /= 2
    prices = pd.DataFrame({column: close * scale for column in PRICES}, days).assign(
        volume=1e6, adj_close=np.cumprod(np.r_[7.0, growth[1:]]))
    dividends = (paid * scale)[paid > 0]
    actions = pd.concat([pd.DataFrame({"kind": "dividend", "value": dividends}),
                         pd.DataFrame({"kind": "split", "value": split[split > 1]})]).sort_index()
    return Download(prices, actions)


def bad(answers) -> set[int]:
    """The numbers of the questions with a bad answer, counted from 1."""
    return {i for i, (good, _) in enumerate(answers, 1) if good is False}


@pytest.mark.parametrize("split_adjusted", [True, False])
def test_a_source_without_a_fault_gets_only_good_answers(split_adjusted):
    found = invented(split_adjusted)
    assert problems(found, date(2016, 1, 4), STOCK.last) == []
    answers = feasibility.check(STOCK, found, split_adjusted, {"takeover"})
    assert answers == [
        [True, "since 2016-01-04"], [True, "none of 252"], [True, "right"], [True, "3 dividends, 1 split"],
        [True, "until its last day, 2016-12-30"], [True, "takeover listed"]]


def change(table: pd.DataFrame, row: int, column: str, factor: float) -> pd.DataFrame:
    table = table.copy()
    table.iloc[row, table.columns.get_loc(column)] *= factor
    return table


def only(actions: pd.DataFrame, kind: str, factor: float) -> pd.DataFrame:
    """The same actions, with the values of one kind multiplied."""
    return actions.assign(value=actions["value"].where(actions["kind"] != kind, actions["value"] * factor))


def on_a_holiday(prices: pd.DataFrame) -> pd.DataFrame:
    return pd.concat([prices, prices.loc[["2016-07-01"]].set_axis(pd.DatetimeIndex(["2016-07-04"]))]).sort_index()


FAULTS = {
    "a late start": (lambda p, a: (p.iloc[30:], a), {1}),
    "a missing day": (lambda p, a: (p.drop(p.index[50]), a), {2}),
    "a missing price": (lambda p, a: (change(p, 50, "open", np.nan), a), {2}),
    "a day when the exchange was closed": (lambda p, a: (on_a_holiday(p), a), {2}),
    "an early end": (lambda p, a: (p.iloc[:-1], a), {2, 5}),
    "one wrong adjusted price": (lambda p, a: (change(p, 70, "adj_close", 1.01), a), {3}),
    "one wrong closing price": (lambda p, a: (change(p, 70, "close", 0.95), a), {3}),
    "the prices of another company": (lambda p, a: (p * 3, only(a, "dividend", 3)), {3}),
    "no known day": (lambda p, a: (p.drop(pd.Timestamp(STOCK.close[0])), a), {2, 3}),
    "a forgotten dividend": (lambda p, a: (p, a.iloc[1:]), {3, 4}),
    "a forgotten split": (lambda p, a: (p, a[a["kind"] != "split"]), {3, 4}),
    "a split with a wrong ratio": (lambda p, a: (p, only(a, "split", 1.5)), {3, 4}),
}


@pytest.mark.parametrize("split_adjusted", [True, False])
@pytest.mark.parametrize("plant, noticed", FAULTS.values(), ids=FAULTS.keys())
def test_a_planted_fault_is_noticed(plant, noticed, split_adjusted):
    found = invented(split_adjusted)
    faulty = Download(*plant(found.prices, found.actions))
    assert bad(feasibility.check(STOCK, faulty, split_adjusted, {"takeover"})) == noticed


def test_a_takeover_that_is_not_listed_is_noticed():
    assert bad(feasibility.check(STOCK, invented(False), False, set())) == {6}


def test_a_spin_off_is_not_a_split():
    stock = feasibility.Stock("ABC", "Invented", "nowhere", None, 3, {}, "spin-off", SPLIT_DAY)
    found = invented(True)
    answers = feasibility.check(stock, found, True, set())
    assert answers[3:] == [[True, "3 dividends, no splits"], [None, "still listed"],
                           [False, "spin-off listed as a split of 2"]]
    listed = Download(found.prices, found.actions.assign(kind=found.actions["kind"].replace("split", "spin_off")))
    assert feasibility.check(stock, listed, False, set())[5] == [True, "spin-off listed"]


def test_a_spin_off_has_to_show_in_the_adjusted_price():
    """The invented price halves on one day. Here that is a spin-off, so adj_close must not fall with it."""
    stock = feasibility.Stock("ABC", "Invented", "nowhere", None, 3, {}, "spin-off", SPLIT_DAY)
    found = invented(False)
    prices, actions = found.prices, found.actions.assign(kind=found.actions["kind"].replace("split", "spin_off"))
    assert feasibility.check(stock, Download(prices, actions), False, set())[2] == [True, "right"]
    ignored = prices["adj_close"].where(prices.index < pd.Timestamp(SPLIT_DAY), prices["adj_close"] / 2)
    answers = feasibility.check(stock, Download(prices.assign(adj_close=ignored), actions), False, set())
    assert answers[2] == [False, "1 wrong day, the first on 2016-09-01"]


def test_two_sources_are_compared_at_the_prices_of_the_day():
    one, other = invented(True), invented(False)             # only one of them is adjusted for the split
    for found in feasibility.compare(one, other, (True, False)).values():
        assert (found["days"], found["apart"]) == (252, 0) and found["worst"] < 1e-9
    prices = change(change(other.prices, 70, "close", 1.05), 80, "open", 1.002).drop(other.prices.index[10])
    found = feasibility.compare(one, Download(prices, other.actions), (True, False))
    assert [(f["days"], f["apart"], round(f["worst"], 4)) for f in found.values()] == [(251, 1, 0.05), (251, 1, 0.002)]


def test_a_source_that_has_nothing():
    answers = feasibility.check(STOCK, None, True, set())
    assert bad(answers) == {1, 5, 6} and not any(good for good, _ in answers) and all(text for _, text in answers)


# ---------------------------------------------------------------- asking


class Source(Provider):
    name, split_adjusted = "yfinance", True

    def __init__(self, problem):
        self.problem = problem

    def _request(self, symbol, first, last):
        raise self.problem


def sources(monkeypatch, problem):
    def open_one(name):
        if name == "alpaca":
            raise MissingKey("no key yet")
        return Source(problem)
    monkeypatch.setattr(feasibility, "open_provider", open_one)


def test_a_failed_request_is_not_an_answer(monkeypatch):
    sources(monkeypatch, ProviderError("too many requests"))
    with pytest.raises(ProviderError, match="too many requests"):
        feasibility.measure()


def test_the_report_has_no_empty_cell_and_says_what_was_not_tested(monkeypatch):
    sources(monkeypatch, NoData("nothing"))
    answers, apart, tables = feasibility.measure()
    assert answers["alpaca"] is None and len(answers["yfinance"]) == len(feasibility.STOCKS)
    assert not apart and not tables
    text = feasibility.report(answers, apart)
    cells = [cell.strip() for line in text.splitlines() if line.startswith("|") for cell in line.split("|")[1:-1]]
    assert all(cells) and text.count("not tested |") == len(feasibility.QUESTIONS)
    assert "| 1. Can we get daily data since January 2016? | 0 of 13 | not tested |" in text
    assert "without its prices. yfinance: no. alpaca: not tested yet, because its key is missing." in text


def test_both_sources_are_compared_in_the_report(monkeypatch):
    class Same(Source):
        def __init__(self, name):
            self.name = name

        def _request(self, symbol, first, last):
            return invented(True)
    monkeypatch.setattr(feasibility, "STOCKS", tuple(s for s in feasibility.STOCKS if s.symbol in ("JPM", "SIVB")))
    monkeypatch.setattr(feasibility, "open_provider", Same)
    monkeypatch.setattr(feasibility, "ask_events", lambda *_: set())
    answers, apart, tables = feasibility.measure()
    assert list(apart) == ["JPM", "SIVB"] and set(tables["prices"]["source"]) == {"yfinance", "alpaca"}
    assert "| JPMorgan Chase | 252 | no days, 0.00% | no days, 0.00% |" in feasibility.report(answers, apart)


class Alpaca:
    name = "alpaca"

    def __init__(self, listed):
        self.listed, self.asked = listed, []

    def _pages(self, path, params):
        self.asked.append(params)
        yield {"corporate_actions": self.listed}


@pytest.mark.parametrize("listed, expected", [
    ({"cash_mergers": [{"acquiree_symbol": "ABC", "acquirer_symbol": "BUYER"}]}, {"takeover"}),
    ({"cash_mergers": [{"acquiree_symbol": "OTHER", "acquirer_symbol": "ABC"}]}, set()),
    ({"name_changes": [{"old_symbol": "AB", "new_symbol": "ABC"}]}, {"new ticker"}),
    ({"worthless_removals": [{"symbol": "ABC"}], "partial_calls": [{"symbol": "ABC"}]}, {"failure"}),
    (None, set()),
])
def test_other_changes_come_from_alpacas_list(listed, expected):
    source = Alpaca(listed)
    assert feasibility.ask_events(source, STOCK) == expected
    assert source.asked[0]["end"] == "2025-12-31"
    assert feasibility.ask_events(Source(None), STOCK) == set()


def test_the_report_equals_the_run_it_names():
    text = (ROOT / "reports" / "feasibility.md").read_text(encoding="utf-8")
    page, number = re.fullmatch(r"(.+)\n\n\*Run (\d{4}), \d{4}-\d\d-\d\d\.\*\n", text, re.S).groups()
    logged = open_run(int(number)).metrics
    assert page == feasibility.report(logged["answers"], logged["apart"])


def test_every_stock_says_where_its_facts_come_from():
    assert all(re.search(r"\]\(https://", s.published) and s.known for s in feasibility.STOCKS)
    assert len({s.symbol for s in feasibility.STOCKS}) == len(feasibility.STOCKS)
    assert all(day <= stock.last for stock in feasibility.STOCKS for day in [*stock.splits, *(stock.close or ())[:1]])
