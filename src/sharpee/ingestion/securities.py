"""Which company had a ticker on a given day.

Every company has a permanent ID. META also covers its years as FB, and TWTR-2022 left the index in 2022. The table in
configs/index_members.csv is built by scripts/index_members.py.
"""

from datetime import date
from functools import cache

import pandas as pd

from ..config import CONFIGS

TABLE = CONFIGS / "index_members.csv"
FUNDS = ("SPY",)                     # their ticker is their ID


@cache
def members() -> pd.DataFrame:
    """One row per ticker and period in the S&P 500 since October 2013. Both days are included."""
    return pd.read_csv(TABLE, parse_dates=["first_day", "last_day"], keep_default_na=False, encoding="utf-8")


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
