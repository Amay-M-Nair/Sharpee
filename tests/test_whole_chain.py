from dataclasses import replace
from datetime import date
from functools import cache
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from invented import account

from sharpee.backtesting.engine import backtest
from sharpee.backtesting.prepare import prepare
from sharpee.config import load_settings
from sharpee.features.pca_residuals import monthly_factors, residuals
from sharpee.ingestion.provider import DAY
from sharpee.ingestion.securities import company_of, members
from sharpee.portfolio.construction import books, exposures
from sharpee.preprocessing.returns import Openings
from sharpee.strategies.ou import signals
from sharpee.validation.calendar import sessions

# One invented market of 60 real members of the index, from raw prices to money, for the eight points of the proposal
REAL = load_settings()
BASE, START = REAL.costs.base, "2017-10-02"
DAYS = sessions(date(2016, 10, 3), date(2018, 8, 31))
SETTINGS = replace(REAL, pca=replace(REAL.pca, window=100), data=replace(
    REAL.data, first_price_date=DAYS[0].date(), first_decision_date=date(2017, 10, 2), universe_size=40))
PAYDAYS = ("2017-11-15", "2018-02-15", "2018-05-15")
LEAVE = {"MON-2018": "2018-06-06", "TWX-2018": "2018-06-14"}                # their last days of trading
BOTH = pytest.mark.parametrize("name", ["full", "small"])


def invented() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Prices with three factors, a night and a day move, and corporate actions. 1 of 200 openings and 1 of 1,000 days
    is missing."""
    random, table = np.random.default_rng(0), members()
    always = table[(table["first_day"] <= DAYS[0]) & (table["last_day"] >= DAYS[-1])]["security"]
    names = [*sorted({*always} - {"GOOG", "GOOGL"})[:56], "GOOG", "GOOGL", *LEAVE]
    common = random.normal(size=(2 * len(DAYS), 3)) @ random.normal([1, 0, 0], [0.3, 0.7, 0.5], (60, 3)).T
    moves = (common + random.standard_t(4, common.shape)) * random.uniform(0.003, 0.012, 60)
    level = 80 * np.exp(moves.cumsum(axis=0))
    opens, closes = (pd.DataFrame(level[start::2], DAYS, names) for start in (0, 1))
    volume = np.exp(random.normal(14, 1, 60) + random.normal(0, 0.1, closes.shape).cumsum(axis=0))
    gaps, halts = (pd.DataFrame(random.random(closes.shape) < share, DAYS, names) for share in (0.005, 0.001))
    events = [(name, day, "dividend", 0.01) for name in names[::3] for day in PAYDAYS]
    events += [(name, "2018-03-15", "split", 2.0) for name in names[1::6]]
    events += [(name, "2018-04-10", "spin_off", 0.1) for name in names[2::6]]
    actions = []
    for name, day, kind, size in events:                                    # a payment is a share of the price
        before = closes.at[DAYS[DAYS.searchsorted(day) - 1], name]
        actions.append((name, day, kind, size if kind == "split" else size * before))
        for prices in (opens, closes):
            prices.loc[day:, name] *= 1 / size if kind == "split" else 1 - size
        gaps.at[day, name] = halts.at[day, name] = False
    for name, last in LEAVE.items():
        actions.append((name, DAYS[DAYS.searchsorted(last) + 1], "final", 1.05 * closes.at[last, name]))
        halts.loc[DAYS > last, name], gaps.at[last, name], halts.at[last, name] = True, False, False
    table = pd.concat({"open": opens.mask(gaps).stack(future_stack=True), "close": closes.stack(),
                       "volume": pd.DataFrame(volume, DAYS, names).stack()}, axis=1)[~halts.stack()]
    actions = pd.DataFrame(actions, columns=["security", "date", "kind", "value"]).astype({"date": DAY})
    return table.rename_axis(["date", "security"]).reset_index().astype({"date": DAY}), actions


def chain(prices: pd.DataFrame, actions: pd.DataFrame) -> SimpleNamespace:
    ready = prepare(prices, actions, SETTINGS)
    wanted, strength = signals(ready.left, ready.chosen, SETTINGS)
    weights = dict(zip(("full", "small"), books(wanted, strength, ready.stocks, ready.factors, SETTINGS), strict=True))
    found = {name: backtest(book, ready.openings, BASE) for name, book in weights.items()}
    return SimpleNamespace(prices=prices, actions=actions, ready=ready, weights=weights, found=found)


@cache
def market() -> SimpleNamespace:
    return chain(*invented())


@cache
def in_dollars(name: str) -> SimpleNamespace:
    whole = market()
    return account(whole.weights[name], whole.prices, whole.actions, BASE)


@pytest.mark.parametrize("today", ["2017-12-15", "2018-03-29", "2018-06-06"])
def test_look_ahead(today):
    """Other prices, volumes and corporate actions after a day change nothing until then."""
    whole, random = market(), np.random.default_rng(1)
    later = (whole.prices["date"] > today).to_numpy()
    changed = whole.prices[~(later & (random.random(len(later)) < 0.05))].copy()
    later = changed["date"] > today
    changed.loc[later, ["open", "close", "volume"]] *= random.uniform(0.5, 2, (later.sum(), 3))
    other = chain(changed, whole.actions[whole.actions["date"] <= today])
    for name, found in other.found.items():
        real, traded = whole.found[name], found.fills <= today
        assert other.weights[name].loc[:today].equals(whole.weights[name].loc[:today])
        for table in ("held", "trades", "costs", "prices"):
            assert getattr(found, table)[traded].equals(getattr(real, table)[traded])
        assert found.net[found.fills < today].equals(real.net[real.fills < today]) and traded.sum() > 40
        assert not np.allclose(found.net[~traded], real.net[~traded])


@BOTH
def test_timing(name):
    """The first signals are filled at the next opening. What a price did before belongs to nobody, and what it does
    until the opening after that belongs to them."""
    whole = market()
    found, prices, opens = whole.found[name], whole.prices, whole.ready.openings.price
    signal = found.held.index[(found.held.abs() > 1e-9).any(axis=1)][0]
    fill, after = DAYS[DAYS.get_loc(signal) + 1:][:2]
    stock = found.held.loc[signal].abs().idxmax()
    size, trade = found.held.at[signal, stock], found.log().query("signal == @signal and security == @stock").iloc[0]
    assert (trade["fill"], trade["price"]) == (fill, opens.at[fill, stock]) and trade["traded"] == pytest.approx(size)
    gains = {"night": 0, "day": 0.1 * size * opens.at[after, stock] / opens.at[fill, stock]}
    for since, gain in gains.items():                                       # when all its prices begin to be 10% higher
        jump, mine = prices.copy(), prices["security"] == stock
        jump.loc[mine & (jump["date"] >= fill), "close"] *= 1.1
        jump.loc[mine & (jump["date"] >= (fill if since == "night" else after)), "open"] *= 1.1
        other = chain(jump, whole.actions)
        assert other.weights[name].loc[signal].equals(whole.weights[name].loc[signal])
        assert other.found[name].earned[signal] - found.earned[signal] == pytest.approx(gain, abs=1e-12)


@BOTH
def test_positions(name):
    """An account in shares and dollars holds the same, and has the same money."""
    found, book = market().found[name], in_dollars(name)
    assert np.allclose(found.held, book.held.loc[found.fills, found.held.columns], atol=1e-12)
    after = DAYS[DAYS.get_indexer(found.fills) + 1]
    assert np.allclose((1 + found.net).cumprod(), book.money[after], rtol=1e-11)
    assert len(found.net) == (DAYS >= START).sum() - 2


@BOTH
def test_turnover(name):
    """What the engine trades is what the account trades, and what the log lists."""
    found, book = market().found[name], in_dollars(name)
    traded, log = found.trades.abs().sum(axis=1), found.log().set_index("signal")["traded"].abs()
    assert np.allclose(traded, (book.traded / book.money)[found.fills], atol=1e-12)
    assert np.allclose(traded, log.groupby(level=0).sum().reindex(traded.index, fill_value=0))
    assert traded.iloc[0] == pytest.approx(found.held.iloc[0].abs().sum()) and 0.1 < traded.iloc[1:].mean() < 0.7


@BOTH
def test_costs(name):
    """Every dollar that the account pays is in one of the costs, and the rest of its profit is what the book earned."""
    found, book = market().found[name], in_dollars(name)
    money = book.money[found.fills].to_numpy()
    assert np.allclose(found.costs.sum(axis=1) * money, book.paid[found.fills], atol=1e-14)
    profit = book.money[DAYS[DAYS.get_loc(found.fills[-1]) + 1]] - 1
    assert profit == pytest.approx((found.earned * money).sum() - (found.costs.sum(axis=1) * money).sum(), abs=1e-11)


def test_delistings():
    """A company that leaves brings its final value, turns into cash, and is never traded again."""
    whole = market()
    found, moves = whole.found["full"], whole.ready.openings.move
    final = whole.actions.query("kind == 'final'").set_index("security")
    for stock, last in LEAVE.items():
        row, day = found.held.index[found.fills == last].item(), final.at[stock, "date"]
        size, gain = found.held.at[row, stock], final.at[stock, "value"] / found.prices.at[row, stock] - 1
        others = found.held.loc[row].drop(stock) @ moves.loc[day].drop(stock).fillna(0)
        assert size != 0 and found.earned[row] == pytest.approx(others + size * gain)
        assert (found.held.loc[found.fills > last, stock] == 0).all()
        assert found.log().query("security == @stock")["fill"].max() == pd.Timestamp(last)


@BOTH
def test_exposure_limits(name):
    """What is really held after each opening is hedged and inside the limits, unless a trade could not be filled."""
    whole = market()
    found, rules = whole.found[name], REAL.portfolio
    missed = ((found.held - whole.weights[name].loc[found.held.index]).abs() > 1e-12).any(axis=1)
    now = exposures(found.held, whole.ready.factors)
    good = now[~missed]
    assert max(good["net"].abs().max(), good["factor"].max()) < 1e-14 and good["total"].max() < rules.max_gross + 1e-14
    assert good["company"].max() < rules.max_weight + 1e-14 and (name == "full" or good["stocks"].max() == rules.stocks)
    assert 0 < missed.sum() < 50 and 0.01 < now[missed]["net"].abs().max() < 2 * rules.max_weight   # from long to short


@BOTH
def test_missing_data(name):
    """Without an opening price nothing is traded, without a closing price nothing is wanted, and no gap spreads."""
    whole = market()
    found, opens = whole.found[name], whole.ready.openings.price
    closes = whole.prices.pivot(index="date", columns="security", values="close").reindex_like(opens)
    unpriced = opens.loc[found.fills].isna().to_numpy()
    assert (found.trades.to_numpy()[unpriced] == 0).all() and (found.held.to_numpy()[unpriced] != 0).any()
    assert (whole.weights[name].where(closes.isna(), 0) == 0).all(axis=None)
    for table in (found.held, found.trades, found.costs, found.net, whole.weights[name], found.log()):
        assert table.notna().all(axis=None)
    groups = found.held.T.groupby(company_of(found.held.columns)).sum().T
    assert (whole.ready.chosen.loc[START:].sum(axis=1) == 40).all() and groups.shape[1] == 59


@cache
def two_years_of_ou(seed: int, half_life: float) -> dict[str, SimpleNamespace]:
    """100 stocks with three factors and two moves a day. Their residual prices return with this half-life, or never."""
    days, random = sessions(date(2015, 12, 1), date(2019, 3, 29)), np.random.default_rng(seed)
    shocks, price = random.standard_t(4, (2 * len(days), 100)), np.zeros((2 * len(days) + 1, 100))
    for step, shock in enumerate(shocks):
        price[step + 1] = 0.5**(0.5 / half_life) * price[step] + shock
    common = random.normal(size=shocks.shape)[:, :3] @ random.normal([1, 0, 0], [0.3, 1, 1], (100, 3)).T
    moves = (np.diff(price, axis=0) + common) * random.uniform(0.004, 0.015, 100)
    night, day = (pd.DataFrame(moves[start::2], days) for start in (0, 1))
    chosen = pd.DataFrame(True, days[days >= "2016-12-01"], night.columns)
    factors = monthly_factors(night + day, chosen, REAL)
    wanted, strength = (table.loc["2017-04":] for table in signals(residuals(night + day, factors), chosen, REAL))
    move = night + day.shift().fillna(0)                                    # since the opening before
    return {name: backtest(book, Openings(0 * move + 50, move, 0 * move), BASE) for name, book in zip(
        ("full", "small"), books(wanted, strength, chosen, factors, REAL), strict=True)}


def sharpe(returns: pd.Series) -> float:
    return returns.mean() / returns.std() * np.sqrt(252)


@BOTH
def test_ou_earns_money_if_prices_return(name):
    found = two_years_of_ou(0, half_life=10)[name]
    assert len(found.net) == 499 and sharpe(found.earned) > sharpe(found.net) > 5


@BOTH
def test_ou_earns_nothing_on_noise(name):
    """Four markets have a standard error of 0.35. Knowing a single price too early would bring far more."""
    markets = [two_years_of_ou(seed, half_life=np.inf)[name] for seed in range(4)]
    assert abs(np.mean([sharpe(found.earned) for found in markets])) < 3 * 0.35
    assert all(sharpe(found.net) < sharpe(found.earned) - 0.3 for found in markets)
