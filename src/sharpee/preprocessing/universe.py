"""Which stocks may be traded in a month, decided from nothing that came later."""

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from ..config import DATA, ConfigError, Settings, load_settings
from ..ingestion.securities import development, members
from ..registry import DEVELOPMENT, INDEX_MEMBERS, POINT_IN_TIME, RegistryError
from ..validation.calendar import sessions
from .dataset import Dataset, open_dataset


@dataclass(frozen=True)
class Market:
    data: Dataset
    universe: str
    chosen: pd.DataFrame

    @property
    def dataset(self) -> str:
        return self.data.manifest["id"]


def load(name: str, universe: str, folder: Path = DATA, settings: Settings | None = None) -> Market:
    data = open_dataset(name, folder)
    return Market(data, universe, choose(data.prices, universe, settings or load_settings()))


def choose(prices: pd.DataFrame, universe: str, settings: Settings, before: int = 0) -> pd.DataFrame:
    """By day and company: does it belong to the universe? before: trading days before the first decision to include."""
    rules = settings.data
    days = sessions(rules.first_price_date, prices["date"].max())
    first = days[days.searchsorted(pd.Timestamp(rules.first_decision_date)) - before]
    close, volume = (prices.pivot(index="date", columns="security", values=column).reindex(days)
                     for column in ("close", "volume"))
    if universe == INDEX_MEMBERS:
        return (in_index(days, close.columns) & close.notna()).loc[first:]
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
    return monthly.loc[first:]


def tradable(chosen: pd.DataFrame, prices: pd.DataFrame, settings: Settings) -> pd.DataFrame:
    """The chosen companies of each day, without those that have no closing price, as after they left the market, and
    without those that cannot be sold short, because the hedge can turn any position into a short one."""
    barred = [*settings.portfolio.not_shortable]
    if unknown := {*barred} - {*chosen.columns}:
        raise ConfigError(f"portfolio.yaml: not_shortable has {', '.join(sorted(unknown))}, unknown in the data")
    close = prices.pivot(index="date", columns="security", values="close")
    can = chosen & close.notna().reindex(index=chosen.index, columns=chosen.columns, fill_value=False)
    return can & ~can.columns.isin(barred)


def in_index(days: pd.DatetimeIndex, companies: pd.Index) -> pd.DataFrame:
    inside = pd.DataFrame(False, days, companies)
    for row in members().itertuples():
        if row.security in companies:
            inside.loc[row.first_day:row.last_day, row.security] = True
    return inside


def coverage(prices: pd.DataFrame, settings: Settings) -> pd.Series:
    """By year, the share of member-days with a price."""
    days = sessions(settings.data.first_decision_date, prices["date"].max())
    inside = in_index(days, pd.Index(members()["security"].unique()))
    close = prices.pivot(index="date", columns="security", values="close").reindex(index=days, columns=inside.columns)
    have, wanted = ((table & inside).sum(axis=1).groupby(days.year).sum() for table in (close.notna(), inside))
    return have / wanted
