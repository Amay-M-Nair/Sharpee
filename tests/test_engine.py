from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
from invented import DAYS

from sharpee.backtesting.costs import KINDS, paid
from sharpee.backtesting.engine import EngineError, backtest
from sharpee.config import CostLevels, load_settings
from sharpee.ingestion.provider import DAY
from sharpee.preprocessing.returns import openings

NOTHING = pd.DataFrame({"security": [], "date": pd.DatetimeIndex([], dtype=DAY), "kind": [], "value": []})
COSTS = load_settings().costs
FREE = COSTS.scenarios["free"]


def listed(opens: pd.DataFrame) -> pd.DataFrame:
    """A row for each company and day, as in the data. An opening price can be missing."""
    return opens.rename_axis(index="date", columns="security").stack(future_stack=True).rename("open").reset_index()


# 5 July is a holiday, and on 7 July there is no opening auction of A
OPENS = pd.DataFrame({"A": [90, 100, 150, np.nan, 120], "B": [40, 50, 50, 25, 30], "C": [19, 19, 21, 20, 22]},
                     pd.DatetimeIndex([f"2021-07-{day:02}" for day in (1, 2, 6, 7, 8)], dtype=DAY))
WEIGHTS = pd.DataFrame({"A": [0.5, 0.5, 0], "B": [-0.5, -0.5, -0.4], "C": [0, 0, 0.4]}, OPENS.index[:3])


def test_three_days_worked_out_by_hand():
    # 1 July: A is bought at 100, and B sold at 50. A rises by half and B stays, so the book gains 25%. Of 125, A is 75
    #         now, which is 60%, and B is -50, which is -40%
    # 2 July: Back to 50% each, so 10% are sold of both, at 150 and 50. B falls by half, which brings 25% again. What A
    #         does is not known, as it has no opening price. Of 125, A is still 50, or 40%, and B is -25, or -20%
    # 6 July: A should be sold, but cannot. B goes from -20 to -40% at 25, and C is bought at 20. Then A opens 20% lower
    #         than two days before, B rises by 20%, and C by 10%: -8 - 8 + 4%
    found = backtest(WEIGHTS, openings(listed(OPENS), NOTHING), FREE)
    assert np.allclose(found.held, [[0.5, -0.5, 0], [0.5, -0.5, 0], [0.4, -0.4, 0.4]])
    assert np.allclose(found.trades, [[0.5, -0.5, 0], [-0.1, -0.1, 0], [0, -0.2, 0.4]])
    assert np.allclose(found.net, [0.25, 0.25, -0.12]) and found.net.index.equals(WEIGHTS.index)
    log = [f"{trade.signal:%d}-{trade.fill:%d} {trade.security} {trade.price:g} {trade.traded:+.0%}"
           for trade in found.log().itertuples()]
    assert log == ["01-02 A 100 +50%", "01-02 B 50 -50%", "02-06 A 150 -10%", "02-06 B 50 -10%", "06-07 B 25 -20%",
                   "06-07 C 20 +40%"]


def test_rounding_is_not_a_trade():
    opens = pd.DataFrame(50.0, OPENS.index, ["A"])
    weights = pd.DataFrame({"A": [0.3, 0.1 + 0.2, 0.3]}, OPENS.index[:3])
    found = backtest(weights, openings(listed(opens), NOTHING), FREE)
    assert (found.trades["A"] != 0).all() and len(found.log()) == 1


def test_a_fill_before_its_signal_is_an_error():
    prices = openings(listed(OPENS), NOTHING)
    with pytest.raises(EngineError, match="after the close of 2021-07-01 cannot be filled at an opening before"):
        backtest(WEIGHTS, prices, replace(COSTS.base, delay_days=-1))
    with pytest.raises(EngineError, match="a trading day is missing"):
        backtest(WEIGHTS.iloc[[0, 2]], prices, FREE)


def test_a_day_of_delay():
    # The signal of 1 July is filled on 6 July, and then B falls by half. On 7 July, A stays at 40% without a price, and
    # B is sold from -20 to -50%. Then A opens 20% lower, and B 20% higher
    late = replace(FREE, delay_days=COSTS.scenarios["late"].delay_days)
    found = backtest(WEIGHTS, openings(listed(OPENS), NOTHING), late)
    assert np.allclose(found.net, [0.25, -0.08 - 0.10]) and np.allclose(found.trades["B"], [-0.5, -0.3])
    assert found.net.index.equals(OPENS.index[:2]) and found.fills.equals(OPENS.index[2:4])


def test_costs_worked_out_by_hand():
    level = CostLevels(commission_bps=1, spread_bps=2, slippage_bps=3, impact_bps=4, borrow_per_year=0.252,
                       financing_per_year=0.504, delay_days=0)
    # 60% of the book are traded. 40% are short, for 0.1% a day. It holds 120%, so 20% are borrowed, for 0.2% a day
    in_bps = 10_000 * paid(np.array([0, -0.2, 0.4]), np.array([0.4, -0.4, 0.4]), level)
    assert dict(zip(KINDS, in_bps, strict=True)) == pytest.approx({
        "commission": 0.6, "spread": 1.2, "slippage": 1.8, "impact": 2.4, "borrowing": 4, "financing": 4})
    # On the first of the three days, 100% are traded and 50% are short, for 15 bps. So 100 become 124.85, with 75 of A
    found = backtest(WEIGHTS, openings(listed(OPENS), NOTHING), level)
    assert np.allclose(10_000 * found.costs.iloc[0], [1, 2, 3, 4, 5, 0]) and found.net.iloc[0] == pytest.approx(0.2485)
    assert found.trades["A"].iloc[1] == pytest.approx(0.5 - 75 / 124.85)


def test_a_company_that_leaves_the_market_turns_into_cash():
    opens = OPENS.assign(B=[40, 50, 50, np.nan, np.nan])
    left = pd.DataFrame({"security": ["B"], "date": OPENS.index[[3]], "kind": ["final"], "value": [60.0]})
    found = backtest(WEIGHTS, openings(listed(opens), left), FREE)
    # B is sold short at 50 and costs 60 in the end, which is 10% of the book. Its next signal cannot be filled any more
    assert np.allclose(found.net.iloc[:2], [0.25, -0.1]) and np.allclose(found.held["B"], [-0.5, -0.5, 0])
    assert np.allclose(found.trades["B"], [-0.5, -0.1, 0]) and found.held["A"].iloc[2] == pytest.approx(0.5 / 0.9)


def simulated(random: np.random.Generator) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Weights, prices and corporate actions of six companies. Some openings are missing, and F leaves the market."""
    names = list("ABCDEF")
    opens = pd.DataFrame(50 * np.exp(random.normal(0, 0.03, (len(DAYS), 6)).cumsum(axis=0)), DAYS, names)
    gaps = pd.DataFrame(random.random(opens.shape) < 0.1, DAYS, names)
    gaps.loc[DAYS[[10, 20, 30]]] = False
    opens = opens.mask(gaps)
    opens.loc[DAYS[40]:, "F"] = np.nan
    actions = pd.DataFrame([
        ("A", DAYS[10], "split", 2), ("B", DAYS[10], "dividend", 1), ("C", DAYS[20], "spin_off", 6),
        ("D", DAYS[30], "dividend", 2), ("D", DAYS[30], "split", 0.5), ("F", DAYS[40], "final", 44)],
        columns=["security", "date", "kind", "value"]).astype({"date": DAY, "value": float})
    weights = pd.DataFrame(random.normal(size=opens.shape), DAYS, names)
    return weights.div(weights.abs().sum(axis=1), axis=0), listed(opens), actions


def account(weights: pd.DataFrame, prices: pd.DataFrame, actions: pd.DataFrame,
            level: CostLevels) -> tuple[pd.Series, pd.DataFrame]:
    """The same book in shares and dollars: its money at each opening, and then the share of each company."""
    opens, weights = prices.pivot(index="date", columns="security", values="open"), weights.shift(level.delay_days)
    cash, shares, last, money, sizes = 1.0, dict.fromkeys(opens, 0.0), dict.fromkeys(opens, 0.0), {}, {}
    for number, day in enumerate(opens.index):
        for event in actions[actions["date"] == day].sort_values("kind").itertuples():         # cash before a split
            if event.kind == "split":
                shares[event.security] *= event.value
            else:
                cash += shares[event.security] * event.value
            if event.kind == "final":
                shares[event.security] = 0.0
        now = opens.loc[day].dropna()
        last |= now.to_dict()
        money[day] = cash + sum(shares[name] * last[name] for name in opens)
        if number:
            for name, wanted in (weights.loc[opens.index[number - 1]].fillna(0) * money[day] / now).dropna().items():
                dollars = (wanted - shares[name]) * now[name]
                cash -= dollars + abs(dollars) * level.trading_bps / 10_000
                shares[name] = wanted
        sizes[day] = {name: shares[name] * last[name] / money[day] for name in opens}
        cash += money[day] * sum(size for size in sizes[day].values() if size < 0) * level.borrow_per_year / 252
    return pd.Series(money), pd.DataFrame(sizes).T


@pytest.mark.parametrize("level", [COSTS.base, *COSTS.scenarios.values()], ids=["base", *COSTS.scenarios])
def test_an_account_in_shares_and_dollars_comes_to_the_same(level):
    weights, prices, actions = simulated(np.random.default_rng(0))
    found = backtest(weights, openings(prices, actions), level)
    money, sizes = account(weights, prices, actions, level)
    assert len(found.net) == len(DAYS) - 2 - level.delay_days and prices["open"].isna().sum() > 20
    assert np.allclose((1 + found.net).cumprod(), money.iloc[2 + level.delay_days:], rtol=1e-12)
    assert np.allclose(found.held, sizes.loc[found.fills], atol=1e-12)
    assert (found.net < found.earned).all() == (level != FREE)


def test_nothing_is_booked_before_it_is_known():
    random = np.random.default_rng(1)
    weights, prices, actions = simulated(random)
    whole = backtest(weights, openings(prices, actions), COSTS.base)
    for today in DAYS[[12, 25, 39, 41, 55]]:
        later = random.uniform(0.5, 2, len(prices)) * np.where(random.random(len(prices)) < 0.1, np.nan, 1)
        changed = prices.assign(open=prices["open"] * np.where(prices["date"] > today, later, 1))
        found = backtest(weights, openings(changed, actions[actions["date"] <= today]), COSTS.base)
        traded, over = found.fills <= today, found.fills < today
        for name in ("held", "trades", "costs"):
            assert np.array_equal(getattr(found, name)[traded], getattr(whole, name)[traded])
        assert np.array_equal(found.net[over], whole.net[over]) and not np.allclose(found.net, whole.net)
