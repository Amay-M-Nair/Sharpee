from dataclasses import replace
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from sharpee.config import load_settings
from sharpee.features.pca_residuals import Factors, factor_model, monthly_factors, residuals
from sharpee.ingestion.securities import company_of
from sharpee.portfolio.construction import books, exposures, hedged
from sharpee.validation.calendar import sessions

REAL = load_settings()
SHORT = replace(REAL, pca=replace(REAL.pca, window=100))
DAYS = sessions(date(2020, 9, 1), date(2021, 6, 30))
JUNE = pd.Period("2021-06", "M")
STOCKS = pd.Index([*(f"S{n:02}" for n in range(58)), "GOOG", "GOOGL"])


def rules(**changes):
    return replace(REAL, portfolio=replace(REAL.portfolio, **changes))


def fit(loadings, risk, stocks) -> Factors:
    b, risk = pd.DataFrame(loadings, stocks, dtype=float), pd.Series(risk, stocks, dtype=float)
    vectors = b.div(risk, axis=0)
    return Factors(vectors, vectors.div(risk, axis=0), b, None, risk)


def market(random: np.random.Generator) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Returns with three factors, and 40 of the 60 stocks for each month."""
    common = random.normal(size=(len(DAYS), 3)) @ random.normal([1, 0, 0], [0.3, 0.7, 0.5], (60, 3)).T
    returns = (common + random.standard_t(4, (len(DAYS), 60))) * random.uniform(0.005, 0.03, 60)
    months = DAYS.to_period("M")
    inside = {month: random.permutation(60) < 40 for month in months.unique()}
    chosen = pd.DataFrame([inside[month] for month in months], DAYS, STOCKS).loc["2021-02":]
    return pd.DataFrame(returns, DAYS, STOCKS), chosen


def check(full: pd.DataFrame, small: pd.DataFrame, wanted: pd.DataFrame, can: pd.DataFrame, fits: dict):
    """The hedge and every limit, on each day. can: which stocks can be held."""
    for book in (full, small):
        found = exposures(book, fits)
        assert max(found["net"].abs().max(), found["factor"].max()) < 1e-14
        assert found["total"].max() < 1 + 1e-14 and found["company"].max() < REAL.portfolio.max_weight + 1e-14
        assert (book.where(~can, 0) == 0).all(axis=None)
    companies = ((wanted != 0) & can).T.groupby(company_of(wanted.columns)).any().sum()
    held = companies.clip(upper=REAL.portfolio.stocks).where(companies > REAL.pca.factors + 1, 0)    # the hedge takes 4
    assert exposures(small, fits)["stocks"].tolist() == held.tolist()
    assert not (small[["GOOG", "GOOGL"]].abs() > 1e-9).all(axis=1).any()


def test_both_books_worked_out_by_hand():
    # One factor. B, E and F are calm, and the others move twice as much. In the full book, the strategy wants 10, 20,
    # 20, -30, -20 and 0%. It is hedged if 30 x loading - 20 is taken from each calm stock, and a quarter of that from
    # the wild ones. That leaves 15, 10, 10, -25, -30 and 20%, but only 15% are allowed, so all is halved. Cutting
    # the three largest would make it 20% long.
    # The small book has 20 places here, so each of the five gets 5%, and 7.5 x loading - 5 is taken
    table = pd.DataFrame({"loading": [0, 1, 2, 0, 1, 0], "risk": [2, 1, 2, 2, 1, 1], "wanted": [1, 2, 2, -3, -2, 0],
                          "full": [7.5, 5, 5, -12.5, -15, 10], "small": [6.25, 2.5, 2.5, -3.75, -7.5, 0]},
                         list("ABCDEF"))
    wanted = table[["wanted"]].T.set_axis(DAYS[-1:])
    full, small = books(wanted, wanted.abs(), wanted.notna(), {JUNE: fit(table["loading"], table["risk"], table.index)},
                        rules(stocks=20, max_weight=0.15))
    assert (100 * full.iloc[0]).tolist() == pytest.approx(table["full"].tolist(), abs=1e-12)
    assert (100 * small.iloc[0]).tolist() == pytest.approx(table["small"].tolist(), abs=1e-12)


def test_who_gets_a_place_worked_out_by_hand():
    path = [({"A": 1.5, "B": -1.4, "C": 1.3, "D": 2.0}, "A B D"),                          # the three strongest
            ({"A": 0.6, "B": -1.4, "C": 2.5, "D": 2.0}, "A B D"),                          # A is weaker now, but stays
            ({"A": 0.6, "C": 2.5, "D": 2.0}, "A C D"),                                     # B is no longer wanted
            ({"A": -1.3, "C": 2.5, "D": 2.0, "GOOG": 1.4, "GOOGL": 1.5}, "C D GOOGL"),     # A has changed sides
            ({"A": -1.3, "C": 2.5, "D": 2.0, "GOOG": 1.6, "GOOGL": 1.5}, "A C GOOGL"),     # D cannot be held, and one
            ({"A": -1.3, "C": 2.5, "D": 2.0, "GOOG": 1.6}, "A C D")]                       # Alphabet is enough
    signal = pd.DataFrame([signals for signals, _ in path], DAYS[-6:])
    can = pd.DataFrame(True, signal.index, signal.columns)
    can.loc[DAYS[-2], "D"] = False
    fits = {JUNE: fit([1, 3, 2, 5, 4, 4], [2, 1, 1, 2, 1, 1], signal.columns)}
    small = books(np.sign(signal), signal.abs(), can, fits, rules(stocks=3))[1]
    held = [" ".join(sorted(day.index[day.abs() > 1e-9])) for _, day in small.iterrows()]
    assert held == [names for _, names in path]


def test_the_hedge_is_the_pca_projection_with_equal_sides():
    random = np.random.default_rng(0)
    returns = market(random)[0]
    june = factor_model(returns.loc[:"2021-05"], STOCKS[:50], REAL)
    b, q, risk = june.loadings.loc[june.risk.index].to_numpy(), june.weights.to_numpy(), june.risk.to_numpy()

    def projection(wanted: np.ndarray) -> np.ndarray:
        return wanted - q @ (b.T @ wanted)
    wanted = random.normal(size=50)
    balanced = wanted - projection(wanted).sum() / projection(np.ones(50)).sum()        # its projection has equal sides
    found, days = hedged(balanced, b, risk), returns.loc["2021-06"]
    assert np.allclose(found, projection(balanced))
    earned = residuals(days, {JUNE: june})[june.risk.index] @ balanced
    assert np.allclose(days[june.risk.index] @ found, earned)                           # the residuals of its positions

    found = hedged(wanted, b, risk)
    for _ in range(20):                                                                 # no other hedged book is nearer
        other = found + 0.01 * hedged(random.normal(size=50), b, risk)
        assert (risk**2 * (other - wanted)**2).sum() > (risk**2 * (found - wanted)**2).sum()


@pytest.mark.parametrize("draw", [
    lambda random, size: random.choice([-1, 0, 1], size, p=[0.1, 0.75, 0.15]),           # like OU, a few stocks a day
    lambda random, size: random.normal(size=size),                                       # a score for every stock
    lambda random, size: -np.abs(random.standard_t(1.5, size)),                          # wild, and all on one side
], ids=["few", "all", "wild"])
def test_the_hedge_holds_after_every_limit(draw):
    random = np.random.default_rng(1)
    returns, chosen = market(random)
    fits, can = monthly_factors(returns, chosen, SHORT), chosen & (random.random(chosen.shape) < 0.98)
    wanted = pd.DataFrame(draw(random, chosen.shape), chosen.index, STOCKS)
    both = books(wanted, wanted.abs(), can, fits, REAL)
    check(*both, wanted, can, fits)
    assert all((exposures(book, fits)["company"] > REAL.portfolio.max_weight - 1e-14).any() for book in both)


def test_a_real_month():
    # June 2018, without any price: the loadings and volatilities of the 100 stocks, and the s-scores of the positions
    # that OU wants. Monsanto and Time Warner left the market in that month. From then on, their cells are empty
    table = pd.read_csv(Path(__file__).with_name("real_month.csv"), index_col="security")
    signal = table.iloc[:, 4:].T.set_axis(pd.to_datetime(table.columns[4:]))
    fits = {pd.Period("2018-06", "M"): fit(table.iloc[:, 1:4].to_numpy(), table["risk"], table.index)}
    wanted, can = np.sign(signal).fillna(0), signal.notna()
    full, small = books(wanted, signal.abs(), can, fits, REAL)
    check(full, small, wanted, can, fits)
    last = {name: full.index[full[name] != 0][-1].day for name in ("MON-2018", "TWX-2018")}
    assert last == {"MON-2018": 6, "TWX-2018": 14} and small.loc["2018-06-14", "TWX-2018"] < 0
    alphabet = full[["GOOG", "GOOGL"]].abs().sum(axis=1)            # on one day, both together would have more than 10%
    assert alphabet.max() == pytest.approx(0.1) and exposures(full, fits)["total"].idxmin() == alphabet.idxmax()


def test_all_signals_are_treated_alike():
    random = np.random.default_rng(2)
    returns, chosen = market(random)
    fits = monthly_factors(returns, chosen, SHORT)
    wanted, strength = (pd.DataFrame(random.normal(size=chosen.shape), chosen.index, STOCKS) for _ in range(2))
    strength = strength.abs()
    both = books(wanted, strength, chosen, fits, REAL)
    for again in (books(70 * wanted, strength / 3, chosen, fits, REAL),                  # in other units
                  [-book for book in books(-wanted, strength, chosen, fits, REAL)]):     # with the sides exchanged
        assert all(np.allclose(one, other, atol=1e-14) for one, other in zip(both, again, strict=True))
    changed = wanted.copy()
    changed.loc["2021-04-16":] = random.normal(size=changed.loc["2021-04-16":].shape)
    for one, other in zip(both, books(changed, strength, chosen, fits, REAL), strict=True):
        assert one.loc[:"2021-04-15"].equals(other.loc[:"2021-04-15"])
        assert not np.isclose(one, other).all(axis=1)[one.index > "2021-04-15"].any()


def test_exposures_worked_out_by_hand():
    weights = pd.DataFrame({"AAPL": [0.3], "GOOG": [-0.2], "GOOGL": [-0.1], "XOM": [0.1], "SPY": [0.0]}, DAYS[-1:])
    loadings = [[1, 0], [2, 1], [1, 1], [-1, 0], [1, 0]]               # 0.3 - 0.4 - 0.1 - 0.1, and -0.2 - 0.1
    found = exposures(weights, {JUNE: fit(loadings, [1] * 5, weights.columns)}).iloc[0]
    right = {"total": 0.7, "net": 0.1, "factor": 0.3, "company": 0.3, "stocks": 4,
             "Energy and utilities": 0.1, "Technology and communications": 0}
    assert found.to_dict() == pytest.approx(right, abs=1e-12)
