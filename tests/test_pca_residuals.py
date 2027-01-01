from dataclasses import replace
from datetime import date
from itertools import permutations

import numpy as np
import pandas as pd
import pytest
from invented import listed

from sharpee.config import load_settings
from sharpee.features.pca_residuals import Factors, factor_model, monthly_factors, overlap, residuals, shrunk
from sharpee.preprocessing.returns import signal_returns
from sharpee.preprocessing.universe import choose
from sharpee.registry import POINT_IN_TIME
from sharpee.validation.calendar import sessions

REAL = load_settings()
DAYS = sessions(date(2020, 1, 2), date(2021, 6, 30))
STOCKS = [f"S{n:02}" for n in range(60)]
JUNE = pd.Period("2021-06", "M")
FIRST = DAYS.searchsorted(JUNE.start_time)
VARIANTS = pytest.mark.parametrize("matrix, shrinkage", [
    ("correlation", False), ("covariance", False), ("correlation", True), ("covariance", True)])


def pca(**changes):
    return replace(REAL, pca=replace(REAL.pca, **changes))


def simulated() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Returns with three planted factors, these factors, and what is left without them."""
    random = np.random.default_rng(0)
    planted = random.standard_t(5, (len(DAYS), 3)) * [0.010, 0.008, 0.007]
    loadings = random.normal([1, 0, 0], [0.3, 1, 1], (len(STOCKS), 3))
    rest = random.standard_t(5, (len(DAYS), len(STOCKS))) * random.uniform(0.005, 0.015, len(STOCKS))
    return (pd.DataFrame(planted @ loadings.T + rest, DAYS, STOCKS), pd.DataFrame(planted, DAYS),
            pd.DataFrame(rest, DAYS, STOCKS))


def always(stocks: list[str]) -> pd.DataFrame:
    days = DAYS[DAYS >= "2021-01-04"]
    return pd.DataFrame([[name in stocks for name in STOCKS]] * len(days), days, STOCKS)


@pytest.mark.parametrize("matrix, a, b, c, left", [
    # Around their averages, A moves twice as much as B, so V is (1, 1) / √2 and the factor A / 2 + B. C has half of it.
    # On a day with 3%, 1% and 2%: (3 - 2 x 1) / 2, (1 - 3 / 2) / 2 and 2 - (3 / 2 + 1) / 2
    ("correlation", (7, -5, 3, -1), (4, -2, 0, 2), (5, -1, 0, 0), (0.5, -0.25, 0.75)),
    # The covariances are like 5, 2 and 2, so V is (2, 1) / √5 and the factor 2 x A + B. C has a quarter of it.
    # On the same day: (3 - 2 x 1) / 5, (4 x 1 - 2 x 3) / 5 and 2 - (2 x 3 + 1) / 4
    ("covariance", (3, -3, 1, -1), (2, 0, 0, -2), (4, -0.5, -0.5, 1), (0.2, -0.4, 0.25)),
])
def test_residuals_worked_out_by_hand(matrix, a, b, c, left):
    window = pd.DataFrame({"A": a, "B": b, "C": c}, DAYS[FIRST - 4:FIRST], dtype=float)
    fit = factor_model(window, ["A", "B"], pca(matrix=matrix, factors=1))
    today = pd.DataFrame({"A": [3.0], "B": [1.0], "C": [2.0]}, DAYS[[FIRST]])
    assert residuals(today, {JUNE: fit}).iloc[0].tolist() == pytest.approx(left)


@pytest.mark.parametrize("matrix", ["correlation", "covariance"])
def test_weights_and_loadings_are_scaled_as_the_specification_says(matrix):
    window = simulated()[0]
    fit = factor_model(window, STOCKS[:50], pca(matrix=matrix, factors=3))
    spread = window[STOCKS[:50]].std() if matrix == "correlation" else pd.Series(1.0, STOCKS[:50])
    vectors = fit.weights.mul(spread, axis=0)
    assert np.allclose(fit.risk, spread) and np.allclose(vectors.T @ vectors, np.eye(3)) and (vectors.sum() > 0).all()
    assert np.allclose(fit.loadings.loc[STOCKS[:50]], vectors.mul(spread, axis=0)) and len(fit.loadings) == 60


@VARIANTS
def test_planted_factors_are_found(matrix, shrinkage):
    returns, planted, rest = simulated()
    settings = pca(matrix=matrix, shrinkage=shrinkage, factors=3)
    fit = factor_model(returns.loc[:"2020"], STOCKS[:50], settings)
    portfolios, later = (returns[STOCKS[:50]] @ fit.weights).loc["2021":], planted.loc["2021":]
    missed = later - (portfolios @ np.linalg.lstsq(portfolios, later)[0]).to_numpy()
    assert (missed.var() < 0.1 * later.var()).all()

    found = residuals(returns, monthly_factors(returns, always(STOCKS[:50]), settings))
    assert found.index.equals(later.index) and found.columns.equals(returns.columns)
    alike = found.corrwith(rest)
    assert alike[:50].mean() > 0.9 and alike[50:].mean() > 0.9           # those in the PCA, and the others
    for factor in later:
        before, after = (table.corrwith(later[factor]).abs().mean() for table in (returns.loc["2021":], found))
        assert before > 0.25 and after < 0.1                             # unrelated series of 124 days have 0.07


def test_a_fit_sees_the_days_before_its_month_and_no_others():
    returns, chosen, settings = simulated()[0], always(STOCKS), pca(window=80)
    fits = monthly_factors(returns, chosen, settings)
    for day, seen in ((FIRST - 81, False), (FIRST - 80, True), (FIRST - 1, True), (FIRST, False)):
        changed = returns.copy()
        changed.iloc[day] *= np.linspace(-3, 3, 60)
        again = monthly_factors(changed, chosen, settings)[JUNE]
        assert np.allclose(again.weights, fits[JUNE].weights) != seen
    days = returns.loc["2021-06"]
    own = days - days @ fits[JUNE].weights @ fits[JUNE].loadings.T
    assert np.allclose(residuals(returns, fits).loc["2021-06"], own)


def test_gaps():
    returns, settings, chosen = simulated()[0], pca(window=100), always(STOCKS[:50])
    returns.iloc[:FIRST - 97, 0] = np.nan                                # 97 returns in the window of June, too few
    returns.iloc[:FIRST - 98, 1] = np.nan
    returns.iloc[FIRST + 5, 2] = np.nan
    fits = monthly_factors(returns, chosen, settings)
    found = residuals(returns, fits).loc["2021-06"]
    assert found["S00"].isna().all() and "S00" not in fits[JUNE].weights.index and len(fits[JUNE].weights) == 49
    assert found["S01"].notna().all() and found.index[found["S02"].isna()].tolist() == [DAYS[FIRST + 5]]
    zero = residuals(returns.fillna(0), fits).loc["2021-06"]
    assert np.allclose(found.drop(columns=["S00", "S02"]), zero.drop(columns=["S00", "S02"]))


def test_overlap_worked_out_by_hand():
    def fit(vectors, stocks="ABCD"):
        return Factors(pd.DataFrame(vectors, list(stocks), dtype=float), None, None, None, None)
    one = fit([[1, 0], [0, 1], [0, 0], [0, 0]])
    turned, half, nothing = ([[0.6, 0.8], [0.8, -0.6], [0, 0], [0, 0]], [[1, 0], [0, 0], [0, 1], [0, 0]],
                             [[0, 0], [0, 0], [1, 0], [0, 1]])
    assert [overlap(one, fit(other)) for other in (turned, half, nothing)] == pytest.approx([1, 0.5, 0])
    # Only B, C and D are in both. There, the second one is the plane of the first, stretched and turned
    one = fit([[0.8, 0.2], [0.5, 0], [0, 0.5], [0, 0]])
    assert overlap(one, fit([[0.1, 0.3], [0.2, -0.3], [0, 0], [0.9, 0.1]], "BCDE")) == pytest.approx(1)


def test_shrinkage_equals_the_published_formulas_pair_by_pair():
    returns = simulated()[0].iloc[:41, :8]
    x, sample = (returns - returns.mean()).to_numpy(), returns.cov().to_numpy()
    average = (returns.corr().to_numpy().sum() - 8) / 56
    target = average * np.outer(returns.std(), returns.std()) + (1 - average) * np.diag(returns.var())
    error = common = distance = 0
    for i, j in permutations(range(8), 2):
        error += (x[:, i]**2 * x[:, j]**2).sum() / 40 - sample[i, j]**2
        common += target[i, j] / sample[i, i] * ((x[:, i]**3 * x[:, j]).sum() / 40 - sample[i, i] * sample[i, j])
        distance += (target[i, j] - sample[i, j])**2
    share = (error - common) / distance / 40
    assert 0.1 < share < 0.9
    assert np.allclose(shrunk(x), share * target + (1 - share) * sample, rtol=1e-9, atol=0)
    fit = factor_model(returns, returns.columns, pca(matrix="covariance", shrinkage=True, factors=1))
    assert np.allclose(fit.weights[0].abs(), np.abs(np.linalg.eigh(shrunk(x))[1][:, -1]), rtol=1e-9)


def test_changing_every_later_price_changes_no_residual_until_then():
    companies = ["AAPL", "CSCO", "DIS", "INTC", "JNJ", "JPM", "KO", "MSFT", "PEP", "PG", "WMT", "XOM"]
    settings = pca(window=60, factors=2)
    settings = replace(settings, data=replace(settings.data, first_price_date=DAYS[0].date(), universe_size=8,
                                              first_decision_date=date(2021, 1, 4), dollar_volume_days=5))
    random = np.random.default_rng(3)
    moves = random.normal(0, 0.01, (len(DAYS), 1)) + random.normal(0, 0.01, (len(DAYS), 12))
    close = pd.DataFrame(50 * np.exp(moves.cumsum(0)), DAYS, companies)
    volume = pd.DataFrame(random.uniform(1, 2, close.shape), DAYS, companies)
    actions = listed((DAYS[200], "split", 2), (DAYS[300], "dividend", 1)).assign(security="KO").reset_index()

    def chain(close, volume):
        long = pd.concat({"close": close.stack(), "volume": volume.stack()}, axis=1).dropna()
        prices = long.rename_axis(["date", "security"]).reset_index()
        chosen, returns = choose(prices, POINT_IN_TIME, settings, before=60), signal_returns(prices, actions)
        return chosen, residuals(returns, monthly_factors(returns, chosen, settings))
    chosen, whole = chain(close, volume)
    assert whole.index[0] == pd.Timestamp("2020-10-01") and (chosen.sum(axis=1) == 8).all()
    assert len(chosen.drop_duplicates()) > 5 and whole.notna().all(axis=None)
    for cut in ("2020-10-15", "2021-01-29", "2021-02-01", "2021-05-28", "2021-06-10"):
        scramble = random.uniform(0.5, 2, close.shape) * np.where(random.random(close.shape) < 0.01, np.nan, 1)
        scramble[DAYS <= cut] = 1
        changed = chain(close * scramble, volume * scramble)[1]
        assert np.allclose(changed.loc[:cut], whole.loc[:cut])
        assert not np.isclose(changed.loc[cut:].iloc[1:], whole.loc[cut:].iloc[1:]).any()
