import numpy as np
import pandas as pd
import pytest
from invented import DAYS, listed

from sharpee.config import LAST_OPEN_DATE
from sharpee.ingestion.provider import DAY
from sharpee.ingestion.securities import known, members
from sharpee.preprocessing.returns import night_returns, openings, signal_returns, total_returns, trade_returns
from sharpee.validation.calendar import sessions
from sharpee.validation.rules import looked_up


def own(security: str) -> pd.DataFrame:
    table = looked_up()
    return table[table["security"] == security]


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
    assert found.tolist()[1:] == pytest.approx([(2 * (52 + 0.5) + 1) / 100 - 1, 51 / 52 - 1])


# signal: the return up to that close, and night: its part up to the open. trade: what a trade decided after it earns.
# since: the same as trade, but on the day of the open on which it is known, and cash: the part of it that was paid out
WORKED_OUT = pd.DataFrame([
    # 2 for 1 on 6 July, and $1 on 7 July. 5 July is a holiday
    ("PAYS", "2021-07-01", 90.00, 100.0, None, None, 0.05, None, None),            # filled at 100, sold for 2 x 52.50
    ("PAYS", "2021-07-02", 100.0, 110.0, 0.10, 0.00, -0.10, 100 / 90 - 1, 0),      # filled at 52.50, sold for 46.25 + 1
    ("PAYS", "2021-07-06", 52.50, 44.00, -0.20, 2 * 52.50 / 110 - 1, 0.20, 0.05, 0),               # 2 x 44 after 110
    ("PAYS", "2021-07-07", 46.25, 54.00, 0.25, (46.25 + 1) / 44 - 1, -0.40, -0.10, 1 / 52.50),     # 54 + 1 after 44
    ("PAYS", "2021-07-08", 55.50, 48.60, -0.10, 55.50 / 54 - 1, None, 0.20, 0),    # filled at 33.30, and then?
    ("PAYS", "2021-07-09", 33.30, 51.03, 0.05, 33.30 / 48.60 - 1, None, -0.40, 0),
    # $1 on 6 July. On 8 July, $5.50 and half a new share for each old one, and on 9 July $44 for each of those
    ("LEAVES", "2021-07-01", 14.00, 14.00, None, None, 0.15, None, None),          # filled at 20, sold for 22 + 1
    ("LEAVES", "2021-07-02", 20.00, 17.50, 0.25, 20 / 14 - 1, None, 20 / 14 - 1, 0),               # cannot be filled
    ("LEAVES", "2021-07-06", None, 20.00, 0.20, None, 0.25, None, None),           # filled at 22, brought 44 / 2 + 5.50
    ("LEAVES", "2021-07-07", 22.00, 25.00, 0.25, 22 / 20 - 1, None, 0.15, 1 / 20),
    ("LEAVES", "2021-07-08", None, 40.00, 0.02, None, None, None, None),
    ("LEAVES", "2021-07-09", None, None, 0.10, None, None, 0.25, None),
    # Without any opening price, as before 2016
    ("OLD", "2021-07-01", None, 10.00, None, None, None, None, None),
    ("OLD", "2021-07-02", None, 11.00, 0.10, None, None, None, None),
], columns=["security", "date", "open", "close", "signal", "night", "trade", "since", "cash"]).astype({"date": DAY})
EVENTS = pd.DataFrame([
    ("PAYS", "2021-07-06", "split", 2.0), ("PAYS", "2021-07-07", "dividend", 1.0),
    ("LEAVES", "2021-07-06", "dividend", 1.0), ("LEAVES", "2021-07-08", "split", 0.5),
    ("LEAVES", "2021-07-08", "spin_off", 5.5), ("LEAVES", "2021-07-09", "final", 44.0),
], columns=["security", "date", "kind", "value"]).astype({"date": DAY})


@pytest.mark.parametrize("returns, column", [
    (signal_returns, "signal"), (night_returns, "night"), (trade_returns, "trade"),
    (lambda *tables: openings(*tables).price, "open"), (lambda *tables: openings(*tables).move, "since"),
    (lambda *tables: openings(*tables).cash, "cash")])
def test_all_companies_by_day_worked_out_by_hand(returns, column):
    right = WORKED_OUT.pivot(index="date", columns="security", values=column)
    found = returns(WORKED_OUT.dropna(subset="close"), EVENTS)
    pd.testing.assert_frame_equal(found, right, check_freq=False)


def test_a_signal_and_its_trade_share_no_price():
    random = np.random.default_rng(4)
    names = pd.MultiIndex.from_product([["AAPL", "KO", "MSFT"], DAYS], names=["security", "date"])

    def with_gaps() -> pd.DataFrame:
        prices = pd.DataFrame(random.uniform(50, 60, (len(names), 2)), names, ["open", "close"]).reset_index()
        prices["open"] = prices["open"].mask(random.random(len(prices)) < 0.2)
        return prices[random.random(len(prices)) > 0.1]
    past, future = with_gaps(), with_gaps()
    actions = listed((DAYS[20], "dividend", 1), (DAYS[30], "split", 2)).assign(security="KO").reset_index()
    signals, trades = signal_returns(past, actions), trade_returns(future, actions)
    for day in DAYS[5:-5]:
        both = pd.concat([past[past["date"] <= day], future[future["date"] > day]])
        assert signal_returns(both, actions).loc[:day].equals(signals.loc[:day])
        assert trade_returns(both, actions).loc[day:].equals(trades.loc[day:])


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
