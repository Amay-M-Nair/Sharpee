"""Which company had a ticker on a given day, and which tickers a company had.

Every company has a permanent ID. META also covers its years as FB, and TWTR-2022 left the index in 2022. The table in
configs/index_members.csv is built by scripts/index_members.py.
"""

import csv
from datetime import date
from functools import cache
from typing import NamedTuple

import pandas as pd

from ..config import CONFIGS, DATA, ROOT, ConfigError, load_settings

TABLE = CONFIGS / "index_members.csv"
PRIVATE = DATA / "reference" / "securities.csv"      # from Sharadar's list, which must not be published
FUNDS = ("SPY",)                     # their ticker is their ID
DAY = pd.Timedelta(days=1)
# The ticker of a company until shortly before it joined the index, and its last day. Alpaca does not join them
EARLIER = {"EVHC-2018": ("AMSG", pd.Timestamp(2016, 12, 1)), "EVRG": ("WR", pd.Timestamp(2018, 6, 4)),
           "INFO-2022": ("MRKT", pd.Timestamp(2016, 7, 12)), "IR": ("GDI", pd.Timestamp(2020, 3, 1))}


@cache
def members() -> pd.DataFrame:
    """One row per ticker and period in the S&P 500 since October 2013. Both days are included."""
    return pd.read_csv(TABLE, parse_dates=["first_day", "last_day"], keep_default_na=False, encoding="utf-8")


@cache
def listed() -> pd.DataFrame:
    """Today's ticker, and the first and last trading day of each company."""
    if not PRIVATE.exists():
        raise ConfigError(f"{PRIVATE.name} is missing. Get it with: python scripts/index_members.py --write")
    return pd.read_csv(PRIVATE, parse_dates=["first_trade", "last_trade"], keep_default_na=False).set_index("security")


def known() -> set[str]:
    return {*members()["security"], *FUNDS}


def development() -> list[str]:
    """The IDs of the 100 development stocks. Their list has the tickers of the last open day."""
    rules = load_settings().data
    with open(ROOT / rules.development_universe, encoding="utf-8", newline="") as file:
        return [security_on(row["ticker"], rules.last_date) for row in csv.DictReader(file)]


def members_on(day: date) -> pd.DataFrame:
    table, day = members(), pd.Timestamp(day)
    return table[(table["first_day"] <= day) & (table["last_day"] >= day)]


def security_on(ticker: str, day: date) -> str:
    if ticker in FUNDS:
        return ticker
    found = members_on(day)
    found = found[found["ticker"] == ticker]["security"]
    if found.empty:
        raise LookupError(f"no member of the index had the ticker {ticker} on {day}")
    return found.item()


def traded(security: str, first: date, last: date) -> tuple[pd.Timestamp, pd.Timestamp]:
    """The first and last day between these two on which the company was in the market."""
    first, last = pd.Timestamp(first), pd.Timestamp(last)
    if security in FUNDS:
        return first, last
    row = listed().loc[security]
    return max(row["first_trade"], first), min(row["last_trade"], last)


class Period(NamedTuple):
    """Days for which a company is asked for by one ticker. It had that ticker for sure from since until as_of."""

    ticker: str
    first: date
    last: date
    since: date
    as_of: date


def periods(security: str, first: date, last: date, old_tickers: bool = True) -> list[Period]:
    """All days from first to last on which the company traded, in the index or not.

    Only the index gives its tickers, so the days before belong to the next one, and the days after to the last one.
    Days on which another company had the ticker are left out, because Alpaca can join the two.
    """
    first, last = pd.Timestamp(first), pd.Timestamp(last)
    if security in FUNDS:
        return [Period(security, first.date(), last.date(), first.date(), last.date())]
    table, traded = members(), listed().loc[security]
    mine = table[table["security"] == security].sort_values("first_day")
    starts = [min(traded["first_trade"], mine["first_day"].iloc[0]), *(mine["last_day"].iloc[:-1] + DAY)]
    ends = [*mine["last_day"].iloc[:-1], max(traded["last_trade"], mine["last_day"].iloc[-1])]
    if not old_tickers:
        start, end = max(starts[0], first).date(), min(ends[-1], last).date()
        return [Period(traded["ticker_today"], start, end, end, end)] if start <= end else []
    found = []
    if security in EARLIER:
        ticker, until = EARLIER[security]
        starts[0] = until + DAY
        if first <= until:
            end = min(until, last).date()
            found.append(Period(ticker, first.date(), end, end, end))
    for row, start, end in zip(mine.itertuples(), starts, ends, strict=True):
        others = table[(table["ticker"] == row.ticker) & (table["security"] != security)]
        start = max([start, first, *(others["last_day"][others["last_day"] < row.first_day] + DAY)])
        end = min([end, last, *(others["first_day"][others["first_day"] > row.last_day] - DAY)])
        if start <= end:
            found.append(Period(row.ticker, start.date(), end.date(), row.first_day.date(), row.last_day.date()))
    return found
