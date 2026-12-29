"""Total returns match a calculation by hand, with published prices, and our table of corporate actions is sound."""

import pandas as pd
import pytest
from invented import listed

from sharpee.config import LAST_OPEN_DATE
from sharpee.ingestion.securities import known, members
from sharpee.preprocessing.returns import total_returns
from sharpee.validation.calendar import sessions
from sharpee.validation.rules import looked_up


def own(security: str) -> pd.DataFrame:
    table = looked_up()
    return table[table["security"] == security]


# the prices on both days, the corporate actions between them, and the calculation
BY_HAND = {
    "NVIDIA, 4 for 1 in 2021": (751.19, 186.12, listed(("2021-07-20", "split", 4)), 4 * 186.12 / 751.19 - 1),
    "NVIDIA, 10 for 1 in 2024": (1208.88, 121.79, listed(("2024-06-10", "split", 10)), 10 * 121.79 / 1208.88 - 1),
    "General Electric, 1 GE HealthCare for 3 shares": (84.98, 70.20, own("GE").loc[["2023-01-04"]],
                                                       (70.20 + 54.13 / 3) / 84.98 - 1),
    "Johnson Controls, shares and cash": (45.45, 48.90, own("JCI").loc[["2016-09-06"]],
                                          (0.8357 * 48.90 + 5.7293) / 45.45 - 1),
}


@pytest.mark.parametrize("before, after, actions, right", BY_HAND.values(), ids=BY_HAND.keys())
def test_a_return_worked_out_by_hand(before, after, actions, right):
    day = actions.index[0]
    prices = pd.Series([before, after], [sessions(day - pd.Timedelta(days=7), day)[-2], day])
    assert total_returns(prices, actions).iloc[1] == pytest.approx(right, abs=1e-5)


@pytest.mark.parametrize("security, last, price, right", [
    ("TWTR-2022", "2022-10-27", 53.70, 54.20 / 53.70 - 1), ("SIVB-2023", "2023-03-09", 106.04, 0.40 / 106.04 - 1)])
def test_the_last_return_is_what_the_shares_brought(security, last, price, right):
    found = total_returns(pd.Series([price], pd.DatetimeIndex([last])), own(security))
    assert found.index[-1] == sessions(pd.Timestamp(last), pd.Timestamp(last) + pd.Timedelta(days=7))[1]
    assert found.iloc[-1] == pytest.approx(right)


def test_a_day_without_a_price_passes_its_payment_on():
    days = sessions(pd.Timestamp("2021-03-01"), pd.Timestamp("2021-03-04"))
    prices = pd.Series([100.0, None, 52.0, 51.0], days)
    found = total_returns(prices, listed((days[1], "split", 2), (days[1], "dividend", 1), (days[2], "dividend", 0.5)))
    assert found.index.tolist() == [days[0], days[2], days[3]]
    assert found.tolist()[1:] == pytest.approx([(2 * 52 + 1.5) / 100 - 1, 51 / 52 - 1])


def test_our_table_is_in_order():
    table = looked_up().reset_index()
    assert set(table["security"]) <= known()
    assert set(table["kind"]) == {"close", "dividend", "split", "spin_off", "final"}
    assert table["date"].isin(sessions(table["date"].min(), LAST_OPEN_DATE)).all() and (table["value"] >= 0).all()
    assert not table.duplicated(["security", "date", "kind"]).any() and table["reason"].str.len().min() > 5
    assert table.sort_values(["security", "date", "kind"]).index.is_monotonic_increasing


def test_every_company_that_left_the_market_while_in_the_index_has_a_final_value():
    final = looked_up().query("kind == 'final'").reset_index().set_index("security")
    left = members().groupby("security")["last_day"].max().reindex(final.index)
    assert len(final) == 96 and (final["date"] - left).dt.days.between(-15, 60).all()
