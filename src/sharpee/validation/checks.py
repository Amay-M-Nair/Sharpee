"""What can still be wrong with a company's prices after the rules. Each check returns the days it doubts, and why.

Of the proposal's nine problems, only duplicates are missing here. The form of a download refuses them, and rules.paid
handles dividends that are listed twice.
"""

from collections.abc import Iterator
from dataclasses import dataclass
from functools import cached_property

import numpy as np
import pandas as pd

from ..config import Validation
from ..ingestion.provider import DAY, Download
from ..preprocessing.returns import given
from .calendar import sessions


@dataclass(frozen=True)
class Company:
    """What the rules made of it, with the first day of each ticker, and the first and last trading day.

    other: the second source, as traded, if it has the company. settled: the days in our own table.
    """

    data: Download
    tickers: list[pd.Timestamp]
    first: pd.Timestamp
    last: pd.Timestamp
    other: Download | None = None
    settled: tuple[pd.Timestamp, ...] = ()

    @property
    def prices(self) -> pd.DataFrame:
        return self.data.prices

    @cached_property
    def given(self) -> pd.DataFrame:
        return given(self.data.actions, self.prices.index)

    @cached_property
    def other_close(self) -> pd.Series:
        close = self.other.prices["close"] if self.other else pd.Series(dtype=float)
        return close.reindex(self.prices.index)

    def moves(self, prices: pd.Series) -> pd.Series:
        """Total returns from one close to the next."""
        return (prices * self.given["split"] + self.given["cash"]) / prices.shift() - 1


Doubts = Iterator[tuple[pd.Timestamp, str]]


def missing_days(c: Company, limits: Validation) -> Doubts:
    """Trading days without a price, up to the last one."""
    days = sessions(c.first, c.prices.index[-1])
    gone = days[~days.isin(c.prices.index)]
    position = days.get_indexer(gone) - np.arange(len(gone))                 # the same for days in a row
    for _, run in pd.Series(gone).groupby(position):
        yield run.iloc[0], f"no price on {len(run)} trading days in a row" if len(run) > 1 else "no price"


def closed_days(c: Company, limits: Validation) -> Doubts:
    days = c.prices.index
    for day in days.difference(sessions(days[0], days[-1])):
        yield day, "a price on a day without trading"


def invalid_prices(c: Company, limits: Validation) -> Doubts:
    p = c.prices
    for column in ("open", "high", "low", "close"):
        for day in p.index[p[column] <= 0]:
            yield day, f"the {column} is not above zero"
    for day in p.index[p["close"].isna()]:
        yield day, "no closing price"
    for day in p.index[p["high"] < p["low"]]:
        yield day, "the highest price is below the lowest"
    for column in ("open", "close"):
        beyond = (p[column] > p["high"] * (1 + limits.max_outside)) | (p[column] < p["low"] * (1 - limits.max_outside))
        for day in p.index[beyond]:
            yield day, f"the {column} lies outside the day's prices"


def odd_volume(c: Company, limits: Validation) -> Doubts:
    usual = c.prices["volume"].rolling(20, min_periods=10).median().shift()
    share = c.prices["volume"] / usual
    for day, value in share[share < limits.min_volume].items():
        yield day, f"only {value:.1%} of the usual volume"


def jumps(c: Company, limits: Validation) -> Doubts:
    """Large moves that the second source does not have."""
    move = c.moves(c.prices["close"])
    same = (move - c.moves(c.other_close)).abs() < 0.01
    for day, value in move[(move.abs() > limits.max_move) & ~same].items():
        yield day, f"a move of {value:+.0%}"


def reversals(c: Company, limits: Validation) -> Doubts:
    """Prices that jump and come back, which look like mean reversion."""
    p, split, cash = c.prices, c.given["split"], c.given["cash"]
    before = (p["close"].shift() - cash) / split
    close, start = (p[column].shift(-1) * split.shift(-1) + cash.shift(-1) for column in ("close", "open"))
    around = {"open": (before, p["close"]), "close": (before, close, p["open"], start)}
    for column, others in around.items():
        away = pd.concat([p[column] / other - 1 for other in others], axis=1)
        known = away.iloc[:, :2].notna().all(axis=1)                        # the opening prices can be missing
        far = [((side > limits.max_reversal) | side.isna()).all(axis=1) for side in (away, -away)]
        same = (column == "close") & ((p["close"] / c.other_close - 1).abs() < limits.max_difference)
        for day in p.index[(far[0] | far[1]) & known & ~same]:
            yield day, f"the {column} is {away.loc[day].abs().min():.0%} away from the prices around it"


def wrong_splits(c: Company, limits: Validation) -> Doubts:
    """A split or spin-off has to explain the day's move."""
    move, actions = c.moves(c.prices["close"]), c.data.actions
    for day, kind, value in actions[actions["kind"].isin(["split", "spin_off"])][["kind", "value"]].itertuples():
        name = "a split of " if kind == "split" else "a spin-off worth $"
        if np.isnan(value):
            yield day, "a spin-off whose value nobody lists"
        elif abs(move.get(day, 0)) > limits.max_split_move:
            yield day, f"{name}{value:.4g} leaves a move of {move[day]:+.0%}"


def returns(c: Company, limits: Validation) -> Doubts:
    """Total returns against those of the second source's adjusted close, where the prices agree.

    Days in our own table are left out. There, the second source is known to be wrong.
    """
    close, theirs = c.prices["close"], c.other_close
    adjusted = (c.other.prices["adj_close"] if c.other else theirs).reindex(close.index)
    mine = close * c.given["split"] / (close.shift() - c.given["cash"]) - 1          # it reinvests all payments
    away = mine - (adjusted / adjusted.shift() - 1)
    same = (close / close.shift() - theirs / theirs.shift()).abs() < limits.max_difference
    for day in close.index[(away.abs() > limits.max_difference) & same & ~close.index.isin(list(c.settled))]:
        yield day, f"a total return {away[day]:+.1%} from that of the second source"


def ticker_changes(c: Company, limits: Validation) -> Doubts:
    """The new ticker has to go on where the old one ended."""
    move = c.moves(c.prices["close"])
    for day in c.tickers[1:]:
        later = move[move.index >= day]
        if len(later) and abs(later.iloc[0]) > limits.max_ticker_move:
            yield later.index[0], f"a move of {later.iloc[0]:+.0%} on the first day under a new ticker"


def delistings(c: Company, limits: Validation) -> Doubts:
    """The prices end when the company left the market. The known date can be a day off."""
    last = c.prices.index[-1]
    early, late = (len(sessions(*days)) - 1 for days in ((last, c.last), (c.last, last)))
    if early > 1:
        yield last, f"the prices end {early} trading days before the company left the market"
    if late > 1:
        yield last, f"the prices go on for {late} trading days after the company left the market"
    if (c.data.actions["source"] == "assumed").any():
        yield last, "it left the market, and nobody has looked up what its shares brought"


def differences(c: Company, limits: Validation) -> Doubts:
    """Closing prices that differ from the second source, one line per stretch of days."""
    ratio = (c.prices["close"] / c.other_close).dropna()
    apart = (ratio - 1).abs() > limits.max_difference
    for _, run in ratio[apart].groupby((~apart).cumsum()[apart]):
        days = f", on {len(run)} days in a row" if len(run) > 1 else ""
        yield run.index[0], f"{run.iloc[0] - 1:+.1%} from the second source{days}"


CHECKS = {
    "missing day": missing_days, "closed day": closed_days, "invalid price": invalid_prices, "odd volume": odd_volume,
    "jump": jumps, "reversal": reversals, "wrong split": wrong_splits, "return": returns,
    "ticker change": ticker_changes, "delisting": delistings, "difference": differences,
}


def doubts(company: Company, limits: Validation) -> pd.DataFrame:
    found = [(day, name, reason) for name, check in CHECKS.items() for day, reason in check(company, limits)]
    return pd.DataFrame(found, columns=["date", "check", "reason"]).astype({"date": DAY})
