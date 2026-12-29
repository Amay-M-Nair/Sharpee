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
from .calendar import sessions


@dataclass(frozen=True)
class Company:
    """What the rules made of it, with the first day of each ticker, and the first and last trading day.

    other: the second source, as traded, if it has the company.
    """

    data: Download
    tickers: list[pd.Timestamp]
    first: pd.Timestamp
    last: pd.Timestamp
    other: Download | None = None

    @property
    def prices(self) -> pd.DataFrame:
        return self.data.prices

    @cached_property
    def factor(self) -> pd.Series:
        """New shares per old share, by day."""
        splits = self.data.actions[self.data.actions["kind"].isin(["split", "spin_off_factor"])]["value"]
        return splits.groupby(level=0).prod().reindex(self.prices.index, fill_value=1.0)

    @cached_property
    def other_close(self) -> pd.Series:
        close = self.other.prices["close"] if self.other else pd.Series(dtype=float)
        return close.reindex(self.prices.index)

    def moves(self, prices: pd.Series) -> pd.Series:
        """From one close to the next, without splits."""
        return prices * self.factor / prices.shift() - 1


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
    p, after = c.prices, c.factor.shift(-1)
    before, following = p["close"].shift() / c.factor, p["close"].shift(-1) * after
    around = {"open": (before, p["close"]), "close": (before, following, p["open"], p["open"].shift(-1) * after)}
    for column, others in around.items():
        away = pd.concat([p[column] / other - 1 for other in others], axis=1)
        known = away.iloc[:, :2].notna().all(axis=1)                        # the opening prices can be missing
        far = [((side > limits.max_reversal) | side.isna()).all(axis=1) for side in (away, -away)]
        same = (column == "close") & ((p["close"] / c.other_close - 1).abs() < limits.max_difference)
        for day in p.index[(far[0] | far[1]) & known & ~same]:
            yield day, f"the {column} is {away.loc[day].abs().min():.0%} away from the prices around it"


def wrong_splits(c: Company, limits: Validation) -> Doubts:
    """A split has to explain the day's move, and both sources have to list it."""
    move = c.moves(c.prices["close"])
    for day, value in move[(c.factor != 1) & (move.abs() > limits.max_split_move)].items():
        yield day, f"a split of {c.factor[day]:.4g} leaves a move of {value:+.0%}"
    if c.other:
        mine, others = (d.actions[d.actions["kind"] != "dividend"] for d in (c.data, c.other))
        for day in mine.index.symmetric_difference(others.index).unique().intersection(c.prices.index):
            who, table = ("the second", others) if day in others.index else ("the first", mine)
            yield day, f"a split or spin-off that only {who} source lists, {table.loc[[day], 'value'].iloc[0]:.4g}"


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


def differences(c: Company, limits: Validation) -> Doubts:
    """Closing prices that differ from the second source, one line per stretch of days."""
    ratio = (c.prices["close"] / c.other_close).dropna()
    apart = (ratio - 1).abs() > limits.max_difference
    for _, run in ratio[apart].groupby((~apart).cumsum()[apart]):
        days = f", on {len(run)} days in a row" if len(run) > 1 else ""
        yield run.index[0], f"{run.iloc[0] - 1:+.1%} from the second source{days}"


CHECKS = {
    "missing day": missing_days, "closed day": closed_days, "invalid price": invalid_prices, "odd volume": odd_volume,
    "jump": jumps, "reversal": reversals, "wrong split": wrong_splits, "ticker change": ticker_changes,
    "delisting": delistings, "difference": differences,
}


def doubts(company: Company, limits: Validation) -> pd.DataFrame:
    found = [(day, name, reason) for name, check in CHECKS.items() for day, reason in check(company, limits)]
    return pd.DataFrame(found, columns=["date", "check", "reason"]).astype({"date": DAY})
