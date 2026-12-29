"""Which stocks may be traded in a month. Decided on the last trading day before it, from nothing that came later."""

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from ..config import DATA, Settings, load_settings
from ..ingestion.securities import development, members
from ..registry import DEVELOPMENT, INDEX_MEMBERS, POINT_IN_TIME, RegistryError
from ..validation.calendar import sessions
from .dataset import Dataset, open_dataset


@dataclass(frozen=True)
class Market:
    """What every later step works on. A run is logged with its data, so it cannot name another universe."""

    data: Dataset
    universe: str
    chosen: pd.DataFrame          # by day and company: does it belong to the universe on that day?

    @property
    def dataset(self) -> str:
        return self.data.manifest["id"]


def load(name: str, universe: str, folder: Path = DATA, settings: Settings | None = None) -> Market:
    data = open_dataset(name, folder)
    return Market(data, universe, choose(data.prices, universe, settings or load_settings()))


def choose(prices: pd.DataFrame, universe: str, settings: Settings) -> pd.DataFrame:
    """By day and company, from the first decision on: does it belong to the universe?"""
    rules = settings.data
    days = sessions(rules.first_price_date, prices["date"].max())
    close, volume = (prices.pivot(index="date", columns="security", values=column).reindex(days)
                     for column in ("close", "volume"))
    if universe == INDEX_MEMBERS:
        return (in_index(days, close.columns) & close.notna()).loc[pd.Timestamp(rules.first_decision_date):]
    window = settings.pca.window + settings.strategies.ou.window
    good = (close.notna().rolling(window).sum() >= rules.min_history * window) & (close > rules.min_price)
    if universe == POINT_IN_TIME:
        good &= in_index(days, close.columns)
        dollars = (close * volume).rolling(rules.dollar_volume_days, min_periods=1).median()
        good &= dollars.where(good).rank(axis=1, ascending=False, method="first") <= rules.universe_size
    elif universe == DEVELOPMENT:
        good &= close.columns.isin(development())
    else:
        raise RegistryError(f"the universe {universe!r} cannot be loaded")
    month = days.to_period("M")
    decided = good[~month.duplicated(keep="last")]                              # on the last trading day of each month
    monthly = decided.set_axis(decided.index.to_period("M") + 1).reindex(month, fill_value=False).set_axis(days)
    return monthly.loc[pd.Timestamp(rules.first_decision_date):]


def in_index(days: pd.DatetimeIndex, companies: pd.Index) -> pd.DataFrame:
    """By day and company: was it in the S&P 500?"""
    inside = pd.DataFrame(False, days, companies)
    for row in members().itertuples():
        if row.security in companies:
            inside.loc[row.first_day:row.last_day, row.security] = True
    return inside


def coverage(prices: pd.DataFrame, settings: Settings) -> pd.Series:
    """By year, the share of days in the index on which a member has a price."""
    days = sessions(settings.data.first_decision_date, prices["date"].max())
    inside = in_index(days, pd.Index(members()["security"].unique()))
    close = prices.pivot(index="date", columns="security", values="close").reindex(index=days, columns=inside.columns)
    have, wanted = ((table & inside).sum(axis=1).groupby(days.year).sum() for table in (close.notna(), inside))
    return have / wanted
