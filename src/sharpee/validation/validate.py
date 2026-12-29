"""The rules and checks on two whole downloads."""

import pandas as pd

from ..config import CONFIGS, Validation
from ..ingestion.alpaca import Alpaca
from ..ingestion.provider import DAY, Download
from ..ingestion.securities import FUNDS, development, members
from ..ingestion.snapshots import Snapshot, SnapshotError
from .calendar import sessions
from .checks import Company, doubts
from .rules import assume_loss, clean, looked_up

HELD = pd.Timedelta(days=60)          # after leaving the index. The stocks are chosen again each month
WARM_UP = 564                         # trading days before a company joins, for the longest windows of PCA and OU
EXPLAINED = CONFIGS / "explained_doubts.csv"


def validate(alpaca: Snapshot, yahoo: Snapshot, limits: Validation) -> tuple[dict[str, Download], pd.DataFrame]:
    """Every company after the rules, and what the checks still doubt.

    Companies in Alpaca's quarantine are left out, or only their years from Yahoo would remain.
    """
    require_pair(alpaca.manifest, yahoo.manifest)
    mine, others, good, found = alpaca.companies(), yahoo.companies(), {}, []
    asked = pd.concat([alpaca.tickers, yahoo.tickers]).drop_duplicates("security").set_index("security")
    tickers = alpaca.tickers.groupby("security")["first_day"].agg(list)
    begin, end = (pd.Timestamp(alpaca.manifest[day]) for day in ("first", "last"))
    table = looked_up()
    table = table[(table.index >= begin) & (table.index <= end)]
    for security in sorted({*mine, *others} - {*alpaca.manifest["quarantined"]}):
        own = table[table["security"] == security]
        data, other = clean(mine.get(security), others.get(security), own, limits.min_auction)
        if data.prices.empty:
            continue
        first, last = asked.loc[security, ["first_trade", "last_trade"]]
        if len(final := data.actions.index[data.actions["kind"] == "final"]):       # some were halted before they left
            last = sessions(begin, final[0])[-2]
        elif last < end and _held_until(security) >= last:
            data = assume_loss(data, limits.unknown_final)
        if data.prices.index[0] >= (begins := pd.Timestamp(Alpaca.first_day)):          # Yahoo lacks the company
            first = max(first, begins)
        company = Company(data, tickers.get(security, []), first, last, other, tuple(own.index))
        found.append(doubts(company, limits).assign(security=security))
        good[security] = Download(data.prices, data.actions.dropna())        # spin-offs without a value are left out
    table = pd.concat(found, ignore_index=True)[["security", "date", "check", "reason"]]
    return good, table.assign(used=used(table))


def _held_until(security: str) -> pd.Timestamp:
    """The last day on which someone could still hold it."""
    days = members().loc[members()["security"] == security, "last_day"]
    return days.max() + HELD if len(days) else pd.Timestamp.min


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


def used(table: pd.DataFrame) -> pd.Series:
    """Is the day read by a later step? For members, that is their time in the index and the warm-up before it."""
    days, periods = sessions(pd.Timestamp.min, pd.Timestamp.max), members()
    begins = days[(days.searchsorted(periods["first_day"]) - WARM_UP).clip(min=0)]
    both = table.reset_index().merge(periods.assign(begins=begins), on="security")
    inside = both[(both["date"] >= both["begins"]) & (both["date"] <= both["last_day"])]["index"]
    return table.index.isin(inside) | table["security"].isin([*FUNDS, *development()])


def explain(doubts: pd.DataFrame) -> pd.Series:
    """The explanation of each doubt that somebody has written, or an empty text. A * stands for every company."""
    table = pd.read_csv(EXPLAINED, encoding="utf-8").astype({"date": DAY}).set_index(["date", "check", "security"])
    found = [doubts[["date", "check"]].assign(security=who) for who in (doubts["security"], "*")]
    own, everyone = (pd.Series(table["explanation"].reindex(pd.MultiIndex.from_frame(keys)).to_numpy(), doubts.index)
                     for keys in found)
    return own.fillna(everyone).fillna("")
