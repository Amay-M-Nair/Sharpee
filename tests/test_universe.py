from dataclasses import replace
from datetime import date
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from sharpee.config import ConfigError, load_settings
from sharpee.ingestion.securities import development
from sharpee.preprocessing import universe
from sharpee.preprocessing.universe import Market, choose, coverage, tradable
from sharpee.registry import DEVELOPMENT, INDEX_MEMBERS, POINT_IN_TIME, RegistryError
from sharpee.validation.calendar import sessions

DAYS = sessions(date(2021, 1, 4), date(2021, 8, 31))
REAL = load_settings()
SETTINGS = replace(REAL, data=replace(REAL.data, first_price_date=DAYS[0].date(), first_decision_date=date(2021, 4, 1),
                                      universe_size=2, dollar_volume_days=5),
                   pca=replace(REAL.pca, window=40), strategies=replace(REAL.strategies, ou=replace(
                       REAL.strategies.ou, window=10)))
MARCH, APRIL = DAYS[DAYS <= "2021-03-31"][-1], "2021-04"


def market(change=lambda close, volume: None, companies=("AAPL", "MSFT", "KO", "PEP")) -> pd.DataFrame:
    """Four quiet companies, the first one traded most, and so on."""
    close = pd.DataFrame(50.0, DAYS, companies)
    volume = pd.DataFrame([1000.0 / (n + 1) for n in range(len(companies))] * np.ones((len(DAYS), 1)), DAYS, companies)
    change(close, volume)
    long = pd.concat({"close": close.stack(), "volume": volume.stack()}, axis=1).dropna()
    return long.rename_axis(["date", "security"]).reset_index()


def chosen(change=lambda close, volume: None, month=APRIL, name=POINT_IN_TIME, settings=SETTINGS, **more) -> list[str]:
    table = choose(market(change, **more), name, settings).loc[month]
    assert (table == table.iloc[0]).all(axis=None)
    return sorted(table.columns[table.iloc[0]])


def test_the_most_traded_members_are_chosen_by_the_median():
    def one_busy_day(close, volume):
        volume.loc[MARCH, "PEP"] = 1e9

    def five_busy_days(close, volume):
        volume.loc[DAYS[(DAYS <= MARCH)][-3:], "PEP"] = 1e9
    assert chosen() == chosen(one_busy_day) == ["AAPL", "MSFT"]
    assert chosen(five_busy_days) == ["AAPL", "PEP"]


def test_a_company_is_chosen_only_while_it_is_in_the_index():
    companies = ("MRNA", "AAPL", "MSFT")                            # Moderna joined on 21 July 2021
    assert chosen(month="2021-07", companies=companies) == ["AAPL", "MSFT"]
    assert chosen(month="2021-08", companies=companies) == ["AAPL", "MRNA"]


@pytest.mark.parametrize("missing, right", [(1, ["AAPL", "MSFT"]), (2, ["KO", "MSFT"])])
def test_the_history_has_to_be_nearly_complete(missing, right):
    def gaps(close, volume):
        close.loc[DAYS[(DAYS < MARCH)][-missing:], "AAPL"] = np.nan
    assert chosen(gaps) == right


def test_the_price_as_traded_has_to_be_above_the_minimum_on_the_day_of_the_choice():
    def cheap(close, volume):
        close.loc[MARCH, "AAPL"] = 5.0

    def cheap_later(close, volume):                 # a split, which adjusted prices would show earlier
        close.loc[DAYS[DAYS > MARCH], "AAPL"] = 0.5

    def not_traded(close, volume):
        close.loc[MARCH, "AAPL"] = np.nan
    assert chosen(cheap) == chosen(not_traded) == ["KO", "MSFT"] and chosen(cheap_later) == ["AAPL", "MSFT"]


@pytest.mark.parametrize("name", [POINT_IN_TIME, DEVELOPMENT, INDEX_MEMBERS])
@pytest.mark.parametrize("cut", ["2021-04-15", "2021-05-28", "2021-06-01", "2021-07-30"])
def test_changing_every_price_after_a_day_changes_no_earlier_choice(name, cut):
    random = np.random.default_rng(5)

    def scramble(close, volume):
        after = DAYS > cut
        close[after] *= random.uniform(0.01, 2, close[after].shape)
        volume[after] *= random.uniform(0.01, 100, volume[after].shape)
        close[after] = close[after].mask(random.random(close[after].shape) < 0.2)
    before, scrambled = (choose(market(change), name, SETTINGS) for change in (lambda close, volume: None, scramble))

    def decided_on(day):
        return day if name == INDEX_MEMBERS else DAYS[DAYS.to_period("M") < day.to_period("M")][-1]
    past = before.index[[decided_on(day) <= pd.Timestamp(cut) for day in before.index]]
    assert len(past) > 5 and before.loc[past].equals(scrambled.loc[past])
    assert before.equals(scrambled) == (len(past) == len(before))


def test_a_company_that_left_the_market_is_still_chosen_but_cannot_be_held():
    def leaves(close, volume):
        close.loc[DAYS[DAYS > "2021-04-15"], "MSFT"] = np.nan
    table = choose(market(leaves), POINT_IN_TIME, SETTINGS)
    can = tradable(table, market(leaves), SETTINGS)
    april = table.loc[APRIL].index
    assert table.loc[april, "MSFT"].all() and can.loc[april, "MSFT"].tolist() == (april <= "2021-04-15").tolist()
    assert can.drop(columns="MSFT").equals(table.drop(columns="MSFT"))


def test_a_stock_that_nobody_lends_cannot_be_held():
    def barred(**stocks):
        return replace(SETTINGS, portfolio=replace(SETTINGS.portfolio, not_shortable=stocks))
    table = choose(market(), POINT_IN_TIME, SETTINGS)
    can = tradable(table, market(), barred(AAPL="an example"))
    assert table["AAPL"].any() and not can["AAPL"].any() and can["MSFT"].equals(table["MSFT"])
    with pytest.raises(ConfigError, match="not_shortable has APPL, unknown in the data"):
        tradable(table, market(), barred(APPL="a typing error"))


def test_the_development_stocks_are_always_the_same_if_they_have_prices():
    assert len(set(development())) == 100 and {"AAPL", "AMD", "META"} <= set(development())
    assert chosen(name=DEVELOPMENT, companies=("AAPL", "KSS-2020", "AMD", "TWTR-2022")) == ["AAPL", "AMD"]


def test_index_members_belong_day_by_day():
    def one_day_without_a_price(close, volume):
        close.loc[DAYS[80], "AAPL"] = np.nan
    table = choose(market(one_day_without_a_price, companies=("AAPL", "MRNA")), INDEX_MEMBERS, SETTINGS)
    assert table.index[~table["AAPL"]].tolist() == [DAYS[80]]
    assert table.index[table["MRNA"]][0] == pd.Timestamp(2021, 7, 21)


@pytest.mark.parametrize("name", [POINT_IN_TIME, INDEX_MEMBERS])
def test_the_choice_can_begin_before_the_first_decision(name):
    july = replace(SETTINGS, data=replace(SETTINGS.data, first_decision_date=date(2021, 7, 1)))
    found = choose(market(), name, july, before=30)
    assert (DAYS[DAYS < "2021-07-01"] >= found.index[0]).sum() == 30
    assert found.equals(choose(market(), name, SETTINGS).loc[found.index[0]:])


def test_a_universe_that_nobody_defined_is_refused():
    with pytest.raises(RegistryError, match="'sample' cannot be loaded"):
        choose(market(), "sample", SETTINGS)


def test_the_data_brings_its_names_along(monkeypatch):
    data = SimpleNamespace(manifest={"id": "clean-12345678"}, prices=market())
    monkeypatch.setattr(universe, "open_dataset", lambda name, folder: data)
    found = universe.load("clean-12345678", POINT_IN_TIME, settings=SETTINGS)
    assert isinstance(found, Market) and (found.dataset, found.universe) == ("clean-12345678", "point_in_time")
    assert found.chosen.loc[APRIL].sum(axis=1).eq(2).all()


def test_coverage_counts_the_member_days_with_a_price(monkeypatch):
    table = pd.DataFrame({"security": ["AAPL", "MSFT"], "first_day": DAYS[0], "last_day": DAYS[-1]})
    monkeypatch.setattr(universe, "members", lambda: table)
    prices = market(lambda close, volume: close.__setitem__("MSFT", close["MSFT"].mask(DAYS.month == 5)))
    days = DAYS[DAYS >= "2021-04-01"]
    assert coverage(prices, SETTINGS).to_dict() == {2021: pytest.approx(1 - (days.month == 5).sum() / len(days) / 2)}
