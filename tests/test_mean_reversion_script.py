from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
from conftest import load

from sharpee.validation.calendar import sessions

script = load("mean_reversion")
DAYS, STOCKS, RUNS = sessions(pd.Timestamp("2015-12-01"), pd.Timestamp("2018-03-29")), 40, 8


class Here:
    """Runs the noise in this process, because a new one could not import a script."""
    def __init__(self, _, initializer, initargs):
        initializer(*initargs)

    def __enter__(self):
        return self

    def __exit__(self, *_):
        return False
    map = staticmethod(map)


@pytest.fixture(autouse=True)
def small(monkeypatch):
    monkeypatch.setattr(script, "ProcessPoolExecutor", Here)
    monkeypatch.setattr(script, "TESTS", replace(script.TESTS, noise_runs=RUNS))
    monkeypatch.setattr(script, "LAST", DAYS[-1])


def market(reverts: bool) -> tuple:
    """Stocks with three factors, in two steps a day. If it reverts, half of every distance is gone after 5 days."""
    random, b = np.random.default_rng(2), 0.5**(1 / 10) if reverts else 1.0
    shocks, price = random.standard_t(4, (2 * len(DAYS), STOCKS)), np.zeros((2 * len(DAYS) + 1, STOCKS))
    for step, shock in enumerate(shocks):
        price[step + 1] = b * price[step] + shock
    common = random.normal(size=(2 * len(DAYS), 3)) @ random.normal([1, 0, 0], [0.3, 1, 1], (STOCKS, 3)).T
    nights, days = (pd.DataFrame((np.diff(price, axis=0) + common)[start::2] / 100, DAYS) for start in (0, 1))
    chosen = pd.DataFrame(True, DAYS[DAYS >= "2017-01-01"], range(STOCKS))
    trades = days.shift(-1) + nights.shift(-2)
    return nights + days, trades, nights, chosen, {script.INDEX: chosen, script.FEW: chosen}


def test_nothing_is_found_in_noise():
    found = script.compare(*market(False))
    checks = script.mean_reversion(found, script.SETTINGS.gates)
    assert not any(check.passed for check in checks) and len(found["noise_runs"]) == RUNS
    noise = found["noise"][script.INDEX]
    assert noise["passing"][0] == pytest.approx(0.78, abs=0.04) and noise["endless"][0] == pytest.approx(0.5, abs=0.06)
    assert noise["old_share"][0] == pytest.approx(0.955, abs=0.02) and abs(noise[script.DECIDES][0]) < 0.02
    text = script.report("clean-1", found | {"coverage": {"2018": 0.9999}})
    assert text.startswith("# Is the mean reversion real?\n\n**Not in a way that we could trade.** Residual prices do ")
    assert "The signal does not rank later returns better than chance." in text and "99.99% in 2018" in text
    assert "nan" not in text and text.count("| **No** |") == 2 and "| **1 day from the next open** |" in text


def test_reversion_is_found():
    numbers, by_day = script.measure(*market(True))[script.INDEX]
    assert numbers["passing"] > 0.9 and numbers["endless"] < 0.15 and numbers["day_to_day"] < -0.03
    assert 4 < script.half_life(pd.DataFrame([numbers["b"]])).iloc[0, 0] < 7
    assert (by_day.mean() > 0.03).all() and script.interval(by_day[script.DECIDES])[1] > 0


@pytest.mark.parametrize("night, fits, after, words", [
    (0.001, True, False, "2.0 more of 100 fits pass. But that is over by the next morning."),
    (-0.001, True, False, "2.0 more of 100 fits pass. The signal does not rank later returns better than chance."),
    (0.001, True, True, "The signal still ranks the returns after the next open, which we can trade."),
])
def test_the_result_in_words(night, fits, after, words):
    found = {"real": {script.INDEX: {"passing": 0.8}}, "noise": {script.INDEX: {"passing": [0.78, 0.77, 0.79]}},
             "ranking": {script.INDEX: {"night": [0.01, night, 0.02]}}}
    assert words in script.in_words(found, fits, after)


def test_the_counts_worked_out_by_hand(monkeypatch):
    nan, days = np.nan, DAYS[-5:]
    monkeypatch.setattr(script, "FIRST", days[0])
    who = pd.DataFrame({"A": True, "B": [False, False, True, True, True]}, days)
    plain = pd.DataFrame({"A": [0.5, 0.5, 0.98, nan, 0.5], "B": [0.5, 0.5, 0.5, 0.5, 1.2]}, days)
    score = pd.DataFrame({"A": [-2, -1, nan, nan, -2], "B": [3, 3, 3, 1, nan]}, days)
    left = pd.DataFrame({"A": [1, 2, 3, 4, 5], "B": [5, 4, 3, 2, 1]}, days, dtype=float)
    numbers, by_day = script.judge(who, left, plain, score, {"later": left})
    # 7 fits belong to a member on that day, 5 of them have a score, 2 have no half-life, and 6 are between 0 and 1.
    # A is long on days 1, 2 and 5, and B short on days 3 and 4. That is 5 of 8 days, in 3 new positions
    assert numbers["passing"] == 5 / 7 and numbers["endless"] == 2 / 7 and numbers["old_share"] == 6 / 7
    assert numbers["old_b"] == 0.5 and numbers["held"] == 5 / 8 and numbers["trades"] == pytest.approx(3 / 8 * 252)
    assert numbers["day_to_day"] == pytest.approx(1)
    assert by_day["later"].iloc[2:].tolist() == pytest.approx([nan, 1, 1], nan_ok=True)               # equal on day 3


def test_the_returns_after_a_signal_worked_out_by_hand():
    left, trades, nights = (pd.DataFrame({"A": values}, dtype=float) for values in (
        [0, 1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024], [3 * 2**day for day in range(12)], [0.25] * 12))
    found = {what: returns["A"] for what, returns in script.later_returns(left, trades, nights).items()}
    first, last = ({what: pick(returns) for what, returns in found.items()}
                   for pick in (lambda returns: returns.iloc[0], pd.Series.last_valid_index))
    assert first == {"night": 0.25, "day": 0.75, "close 1": 1, "close 2": 1 + 2, "close 5": 31, "close 10": 1023,
                     "open 1": 3, "open 2": 3 + 6, "open 5": 93, "open 10": 3069}
    assert (last["night"], last["close 1"], last["close 10"], last["open 1"], last["open 10"]) == (10, 10, 1, 11, 2)


def test_a_coin_turns_whole_days_around(monkeypatch):
    signals, trades, nights, *stocks = market(False)
    monkeypatch.setattr(script, "measure", lambda *tables: {"all": ({"tables": tables}, pd.DataFrame())})
    script.prepare(signals, trades, nights, *stocks)
    (one, other, night, *_), (again, *_) = (script.toss(run)["all"]["tables"] for run in (0, 1))
    turned = one[0] != signals[0]
    assert 0.4 < turned.mean() < 0.6 and one.equals(signals.where(~turned, -signals)) and not one.equals(again)
    assert night.equals(nights.where(~turned, -nights))
    turned = other[0].fillna(0) != trades[0].fillna(0)
    assert 0.4 < turned.mean() < 0.6 and other.equals(trades.where(~turned, -trades))


def test_the_interval_of_independent_days():
    days = pd.Series(np.random.default_rng(0).normal(0.1, 1, 1000))
    average, low, high = script.interval(pd.concat([days, pd.Series([np.nan] * 3)]))
    error = days.std() / np.sqrt(1000)
    assert average == days.mean() and [average - low, high - average] == pytest.approx([1.96 * error] * 2, rel=0.12)
    long = pd.Series(np.repeat(days.to_numpy()[:100], 10))             # ten equal days in a row are worth less
    average, low, high = script.interval(long)
    assert high - low > 2.2 * 2 * 1.96 * long.std() / np.sqrt(1000)
