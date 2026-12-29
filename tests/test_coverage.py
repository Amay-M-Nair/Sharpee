"""The count for Gate 1 counts only real trading days of the right company. All prices are invented."""

import re
from datetime import date

import numpy as np
import pandas as pd
import pytest
from conftest import load

from sharpee.config import ROOT
from sharpee.ingestion import Download, ProviderError
from sharpee.ingestion.pipeline import Answer
from sharpee.registry import open_run
from sharpee.validation.calendar import sessions

coverage = load("coverage")
DAYS = sessions(date(2025, 1, 2), date(2025, 12, 31))
WALK = 50 * np.cumprod(1 + np.random.default_rng(0).normal(0, 0.01, len(DAYS)))


def alpaca(days=DAYS, factor=1.0) -> pd.DataFrame:
    close = pd.Series(WALK, DAYS)[days] * factor
    return pd.DataFrame({"open": close * 1.002, "high": close * 1.01, "low": close * 0.99, "close": close,
                         "volume": 1000.0}, days)


def yahoo(factor=1.0) -> Download:
    nothing = pd.DataFrame({"kind": pd.Series([], dtype="str"), "value": pd.Series([], dtype=float)}, DAYS[:0])
    return Download(alpaca(factor=factor).assign(adj_close=1.0), nothing)


def test_a_day_counts_only_if_shares_were_traded():
    prices = alpaca()
    prices.loc[DAYS[3], "volume"], prices.loc[DAYS[4], "open"], prices.loc[DAYS[5], "close"] = 0, np.nan, np.nan
    found = coverage.traded_days(prices.drop(DAYS[6]), DAYS[:10])
    assert list(found) == [*DAYS[:3], *DAYS[7:10]]


def test_the_same_company_is_recognised_in_spite_of_a_split_that_came_later():
    found = coverage.ratio(yahoo(1 / 4), alpaca(), DAYS)
    assert set(found["kind"]) == {"same"} and np.allclose(found[["open", "close"]], 1, atol=1e-5) and len(found) == 250


def test_single_differences_are_kept():
    prices = alpaca()
    prices.loc[DAYS[100], "close"] *= 1.05
    prices.loc[DAYS[101], "open"] *= 0.97
    found = coverage.ratio(yahoo(), prices, DAYS)
    assert set(found["kind"]) == {"same"}
    assert found["close"].idxmax() == DAYS[100] and found["close"].max() == pytest.approx(1.05, abs=1e-4)
    assert found["open"].idxmin() == DAYS[101]
    assert ((found[["open", "close"]] - 1).abs() > 0.001).sum().tolist() == [1, 1]


def test_a_spin_off_that_yahoo_does_not_list():
    prices = alpaca()
    prices.loc[DAYS[:100], ["open", "high", "low", "close"]] *= 1.304
    found = coverage.ratio(yahoo(), prices, DAYS)
    assert (found["kind"] == "unlisted").sum() == 100 and np.allclose(found[["open", "close"]], 1, atol=0.002)


def test_another_company():
    prices, other = alpaca(), np.random.default_rng(1).normal(0, 0.01, 100)
    prices.loc[DAYS[:100], ["open", "high", "low", "close"]] *= (0.7 * np.cumprod(1 + other))[:, None]
    found = coverage.ratio(yahoo(), prices, DAYS)
    assert (found["kind"] == "other").sum() >= 95 and set(found["kind"][DAYS[111:]]) == {"same"}


def test_only_days_in_the_index_count(monkeypatch):
    monkeypatch.setattr(coverage, "FIRST", date(2025, 1, 2))
    table = pd.DataFrame({"security": ["NEW", "NEW", "GONE-2025"], "ticker": ["OLD", "NEW", "GONE"],
                          "first_day": pd.to_datetime(["2025-01-02", "2025-06-02", "2025-01-02"]),
                          "last_day": pd.to_datetime(["2025-06-01", "2025-12-31", "2025-06-30"])})
    days = coverage.member_days(table)
    assert days["NEW"].equals(DAYS) and days["GONE-2025"].equals(DAYS[DAYS <= "2025-06-30"])


def test_an_answer_that_breaks_the_agreement_stops_the_count(monkeypatch):
    answers = {"GOOD": Answer([], yahoo()), "NONE": Answer([]), "BAD": Answer([], yahoo(), ["a day appears twice"])}
    monkeypatch.setattr(coverage, "ask", lambda source, days, first, last: {name: answers[name] for name in days})
    assert list(coverage.downloads("yfinance", ["GOOD", "NONE"])) == ["GOOD"]
    with pytest.raises(ProviderError, match="a day appears twice"):
        coverage.downloads("yfinance", answers)


def test_companies_that_lost_much_before_they_were_gone(monkeypatch):
    last_trade = pd.Series({"BROKE": "2025-06-27", "BOUGHT": "2025-06-27", "REMOVED": "2025-12-31"})
    monkeypatch.setattr(coverage, "listed", lambda: pd.DataFrame({"last_trade": pd.to_datetime(last_trade)}))
    first = DAYS[DAYS <= "2025-06-30"]
    prices = {name: alpaca(first) for name in ("BROKE", "BOUGHT", "REMOVED")}
    for name in ("BROKE", "REMOVED"):
        prices[name].loc["2025-06-20":, "close"] *= 0.3
    assert list(coverage.fallen(prices, dict.fromkeys(prices, first))) == ["BROKE"]


def test_the_report_equals_the_run_it_names():
    text = (ROOT / "reports" / "coverage.md").read_text(encoding="utf-8")
    page, number = re.fullmatch(r"(.+)\n\n\*Run (\d{4}), \d{4}-\d\d-\d\d\.\*\n", text, re.S).groups()
    assert page == coverage.report(open_run(int(number)).metrics)
    cells = [cell.strip() for line in text.splitlines() if line.startswith("|") for cell in line.split("|")[1:-1]]
    assert all(cells)
