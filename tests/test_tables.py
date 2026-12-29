"""Whatever the source, the stored tables have one form, with the prices that people saw that day."""

from datetime import date

import numpy as np
import pandas as pd
import pytest

from sharpee.ingestion import Download
from sharpee.ingestion.provider import PRICES as COLUMNS
from sharpee.ingestion.provider import problems as broken_agreement
from sharpee.ingestion.tables import KINDS, as_traded, is_split, later_splits, problems, rows, stored
from sharpee.validation.calendar import sessions

DAYS = sessions(date(2025, 11, 3), date(2025, 12, 31))
SPLIT, SPIN_OFF = DAYS[10], DAYS[20]


def traded() -> Download:
    """As people saw it: a price that halves in a 2 for 1 split, and falls by a spin-off later."""
    close = pd.Series(100 + np.sin(np.arange(len(DAYS))), DAYS).round(2)
    close[DAYS >= SPLIT] = (close[DAYS >= SPLIT] / 2).round(2)
    close[DAYS >= SPIN_OFF] = (close[DAYS >= SPIN_OFF] / 1.25).round(2)
    prices = pd.DataFrame({column: close for column in COLUMNS}, DAYS).assign(volume=1000.0, adj_close=1.0)
    actions = pd.DataFrame({"kind": ["dividend", "split", "dividend", "spin_off", "dividend"],
                            "value": [0.80, 2.0, 0.40, 0.1, 0.30]}, [DAYS[5], SPLIT, DAYS[15], SPIN_OFF, DAYS[25]])
    return Download(prices, actions.rename_axis("date"))


def adjusted(later: float = 1.0, spin_off: float = 1.254) -> Download:
    """The same company from a source like Yahoo, which adjusts the past for every later split and spin-off."""
    def factor(days: pd.DatetimeIndex) -> np.ndarray:
        return later * np.where(days < SPLIT, 2, 1) * np.where(days < SPIN_OFF, spin_off, 1)

    found = traded()
    prices, actions = found.prices.copy(), found.actions.copy()
    for column in ("open", "high", "low", "close"):
        prices[column] /= factor(prices.index)
    paid = actions["kind"] == "dividend"
    actions.loc[paid, "value"] /= factor(actions.index[paid])
    prices["volume"] *= factor(prices.index)
    actions["value"] = actions["value"].mask(actions["kind"] == "spin_off", spin_off)
    return Download(prices, actions.assign(kind=actions["kind"].replace("spin_off", "split")))


@pytest.mark.parametrize("ratio, real", [
    (2.0, True), (10.0, True), (1.5, True), (1.25, True), (4 / 3, True), (0.125, True), (1 / 30, True), (0.4, True),
    (1.054, False), (1.281, False), (1.304, False), (2.002, False), (1.046, False), (1 / 1.054, False),
])
def test_a_spin_off_is_told_from_a_split_by_its_ratio(ratio, real):
    assert is_split(ratio) is real


# nothing, two splits, a reverse split, a spin-off, and a spin-off with a reverse split
LATER = [1.0, 4.0, 1.5, 0.1, 1.137, 0.954]


@pytest.mark.parametrize("later", LATER)
def test_adjusted_prices_are_put_back_to_what_people_saw(later):
    found, right = as_traded(adjusted(later), later), traded()
    pd.testing.assert_frame_equal(found.prices, right.prices, check_exact=False, atol=1e-4, rtol=0)
    paid = found.actions["kind"] == "dividend"
    assert np.allclose(found.actions["value"][paid], right.actions["value"][paid.to_numpy()])
    assert broken_agreement(found, DAYS[0].date(), DAYS[-1].date()) == []


def test_the_original_download_is_not_changed():
    source, before = adjusted(4.0), adjusted(4.0)
    as_traded(source, 4.0)
    pd.testing.assert_frame_equal(source.prices, before.prices)
    pd.testing.assert_frame_equal(source.actions, before.actions)


@pytest.mark.parametrize("later", LATER)
def test_a_split_after_the_last_day_is_found_without_asking_for_it(later):
    assert later_splits(as_traded(adjusted(later)), traded()) == pytest.approx(later)


def test_one_wrong_price_does_not_hide_a_split_but_two_different_companies_do():
    wrong = traded()
    wrong.prices.loc[DAYS[-3], "close"] *= 1.05
    assert later_splits(as_traded(adjusted(4.0)), wrong) == 4.0
    wrong.prices["close"] = np.linspace(20, 40, len(DAYS))
    with pytest.raises(ValueError, match="do not move together"):
        later_splits(as_traded(adjusted(4.0)), wrong)
    with pytest.raises(ValueError, match="no day in common"):
        later_splits(traded(), Download(traded().prices.iloc[:0], traded().actions))


def test_both_sources_end_up_in_the_same_form():
    prices, actions = stored("META", "yfinance", as_traded(adjusted()))
    other_prices, other_actions = stored("META", "alpaca", traded())
    assert problems(pd.concat([prices, other_prices]), pd.concat([actions, other_actions])) == []
    assert list(prices.columns) == ["security", "date", "open", "high", "low", "close", "volume", "adj_close", "source"]
    assert list(actions["kind"]) == ["dividend", "split", "dividend", "spin_off_factor", "dividend"]
    assert list(other_actions["kind"]) == ["dividend", "split", "dividend", "spin_off", "dividend"]
    assert {*actions["kind"], *other_actions["kind"]} == set(KINDS)
    assert np.allclose(prices["close"], other_prices["close"], atol=1e-4)


def test_the_values_of_the_source_can_be_kept_as_well():
    prices, actions = rows("META", "yfinance", adjusted(4.0))
    assert problems(prices, actions) == [] and prices["close"].tolist() == adjusted(4.0).prices["close"].tolist()
    assert list(actions["kind"]) == ["dividend", "split", "dividend", "split", "dividend"]


def test_a_company_without_corporate_actions():
    quiet = Download(traded().prices, traded().actions.iloc[:0])
    prices, actions = stored("META", "alpaca", quiet)
    assert actions.empty and problems(prices, actions) == []


def twice(table):
    return pd.concat([table, table.iloc[[0]]])


def later_days(table):
    return table.assign(date=table["date"] + pd.Timedelta(days=9))


FAULTS = {
    "a missing column": (lambda p, a: (p.drop(columns="volume"), a), "the prices have the columns"),
    "text for a number": (lambda p, a: (p, a.astype({"value": "str"})), "the actions have the columns"),
    "an unknown company": (lambda p, a: (p.assign(security="FB"), a), "prices have companies without an ID: FB"),
    "a closed day": (lambda p, a: (later_days(p), a), "prices have days after 2025-12-31"),
    "no day": (lambda p, a: (p, a.assign(date=a["date"].mask(a.index == 0))), "actions have a row without a day"),
    "a day twice": (lambda p, a: (twice(p), a), "two prices from one source on one day"),
    "an action twice": (lambda p, a: (p, twice(a)), "a corporate action appears twice, a dividend on 2025-11-10"),
    "an unknown action": (lambda p, a: (p, a.assign(kind=a["kind"].str.upper())), "unknown kind of action: DIVIDEND"),
    "a dividend of zero": (lambda p, a: (p, a.assign(value=0.0)), "an action has no positive value"),
}


@pytest.mark.parametrize("change, message", FAULTS.values(), ids=FAULTS.keys())
def test_tables_that_break_the_form_are_noticed(change, message):
    found = problems(*change(*stored("META", "alpaca", traded())))
    assert len(found) == 1 and message in found[0]
