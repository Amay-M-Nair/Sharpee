"""The rules and checks on two whole downloads."""

import pandas as pd

from ..config import Validation
from ..ingestion.alpaca import Alpaca
from ..ingestion.provider import Download
from ..ingestion.securities import FUNDS, members
from ..ingestion.snapshots import Snapshot, SnapshotError
from .checks import Company, doubts
from .rules import clean


def validate(alpaca: Snapshot, yahoo: Snapshot, limits: Validation) -> tuple[dict[str, Download], pd.DataFrame]:
    """Every company after the rules, and what the checks still doubt.

    Companies in Alpaca's quarantine are left out, or only their years from Yahoo would remain.
    """
    require_pair(alpaca.manifest, yahoo.manifest)
    mine, others, good, found = alpaca.companies(), yahoo.companies(), {}, []
    asked = pd.concat([alpaca.tickers, yahoo.tickers]).drop_duplicates("security").set_index("security")
    tickers = alpaca.tickers.groupby("security")["first_day"].agg(list)
    for security in sorted({*mine, *others} - {*alpaca.manifest["quarantined"]}):
        data, other = clean(mine.get(security), others.get(security), limits.min_auction)
        if data.prices.empty:
            continue
        good[security] = data
        first, last = asked.loc[security, ["first_trade", "last_trade"]]
        if data.prices.index[0] >= (begins := pd.Timestamp(Alpaca.first_day)):          # Yahoo lacks the company
            first = max(first, begins)
        company = Company(data, tickers.get(security, []), first, last, other)
        found.append(doubts(company, limits).assign(security=security))
    table = pd.concat(found, ignore_index=True)[["security", "date", "check", "reason"]]
    return good, table.assign(in_index=_in_index(table))


def require_pair(alpaca: dict, yahoo: dict):
    """Refuse two downloads that do not belong together."""
    for manifest, source in ((alpaca, "alpaca"), (yahoo, "yfinance")):
        if manifest["source"] != source:
            raise SnapshotError(f"{manifest['id']} is not from {source}")
    if [alpaca[day] for day in ("first", "last")] != [yahoo[day] for day in ("first", "last")]:
        raise SnapshotError(f"{alpaca['id']} and {yahoo['id']} cover different days")
    one, other = ({*m["companies"], *m["no_data"], *m["quarantined"]} for m in (alpaca, yahoo))
    if one != other:
        raise SnapshotError(f"only one of the downloads was asked for {', '.join(sorted(one ^ other)[:10])}")


def _in_index(table: pd.DataFrame) -> pd.Series:
    """The benchmark counts as well."""
    both = table.reset_index().merge(members(), on="security")
    inside = both[(both["date"] >= both["first_day"]) & (both["date"] <= both["last_day"])]["index"]
    return table.index.isin(inside) | table["security"].isin(FUNDS)
