"""The rules and checks on two whole downloads."""

import pandas as pd

from ..config import Validation
from ..ingestion.alpaca import Alpaca
from ..ingestion.provider import Download
from ..ingestion.securities import FUNDS, listed, members
from ..ingestion.snapshots import Snapshot
from .checks import Company, doubts
from .rules import clean


def validate(alpaca: Snapshot, yahoo: Snapshot, limits: Validation) -> tuple[dict[str, Download], pd.DataFrame]:
    """Every company after the rules, and what the checks still doubt."""
    mine, others, good, found = alpaca.companies(), yahoo.companies(), {}, []
    tickers = alpaca.tickers.groupby("security")["first_day"].agg(list)
    first, last = (pd.Timestamp(alpaca.manifest[day]) for day in ("first", "last"))
    since = max(first, pd.Timestamp(Alpaca.first_day))
    for security in sorted({*mine, *others}):
        data, other = clean(mine.get(security), others.get(security), limits.min_auction)
        if data.prices.empty:
            continue
        good[security] = data
        days = _traded(security, first if data.prices.index[0] < since else since, last)
        company = Company(data, tickers.get(security, []), *days, other)
        found.append(doubts(company, limits).assign(security=security))
    table = pd.concat(found, ignore_index=True)[["security", "date", "check", "reason"]]
    return good, table.assign(in_index=_in_index(table))


def _traded(security: str, first: pd.Timestamp, last: pd.Timestamp) -> tuple[pd.Timestamp, pd.Timestamp]:
    """The first and last day between these two on which the company was in the market."""
    if security in FUNDS:
        return first, last
    row = listed().loc[security]
    return max(row["first_trade"], first), min(row["last_trade"], last)


def _in_index(table: pd.DataFrame) -> pd.Series:
    """The benchmark counts as well."""
    both = table.reset_index().merge(members(), on="security")
    inside = both[(both["date"] >= both["first_day"]) & (both["date"] <= both["last_day"])]["index"]
    return table.index.isin(inside) | table["security"].isin(FUNDS)
