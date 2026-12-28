"""Which company is behind a ticker on a given day (1.3).

A ticker is not a name. FB became META, and DOW has been two companies. So every company in the index has a permanent
ID, and configs/index_members.csv says which tickers it had, and on which days:

    META         Meta Platforms, also for its years as FB
    TWTR-2022    Twitter, which is no longer in the index. 2022 was its last year there

An ID was given once, by what was known at the end of 2025, and never changes. Two share classes are two securities,
such as GOOG and GOOGL. The table is built and checked by scripts/index_members.py.
"""

from datetime import date
from functools import cache

import pandas as pd

from ..config import CONFIGS

TABLE = CONFIGS / "index_members.csv"
FUNDS = ("SPY",)                     # not in the index. Their ticker is their ID


@cache
def members() -> pd.DataFrame:
    """Every ticker that a company had while it was in the S&P 500, from October 2013 to December 2025.

    first_day and last_day are both included. A company that changed its ticker, or came back later, has several rows.
    """
    return pd.read_csv(TABLE, parse_dates=["first_day", "last_day"], keep_default_na=False, encoding="utf-8")


def members_on(day: date) -> pd.DataFrame:
    """The rows of all companies that were in the index on this day."""
    table, day = members(), pd.Timestamp(day)
    return table[(table["first_day"] <= day) & (table["last_day"] >= day)]


def security_on(ticker: str, day: date) -> str:
    """The ID of the company that had this ticker on this day."""
    if ticker in FUNDS:
        return ticker
    found = members_on(day)
    found = found[found["ticker"] == ticker]["security"]
    if found.empty:
        raise LookupError(f"no member of the index had the ticker {ticker} on {day}")
    return found.item()
