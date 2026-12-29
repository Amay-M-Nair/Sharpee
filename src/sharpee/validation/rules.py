"""What is done about the known faults of both sources. A price that cannot be trusted is left out, never guessed."""

import pandas as pd

from ..ingestion.alpaca import Alpaca
from ..ingestion.provider import Download
from ..ingestion.tables import as_traded, later_splits


def clean(alpaca: Download | None, yahoo: Download | None, min_auction: float) -> tuple[Download, Download | None]:
    """One company's prices and corporate actions after the rules, and Yahoo's answer as traded, to compare.

    Before Alpaca's first day, everything comes from Yahoo. Those years have no official opening price.
    """
    other = comparable(yahoo, alpaca) if yahoo else None
    parts = [alpaca] if alpaca else []
    if other:
        begins = pd.Timestamp(Alpaca.first_day)
        parts.insert(0, Download(*(table[table.index < begins] for table in (other.prices, other.actions))))
    prices, actions = (pd.concat(tables) for tables in zip(*((p.prices, p.actions) for p in parts), strict=True))
    return Download(official(trading_days(prices), min_auction), paid(actions, other)), other


def comparable(yahoo: Download, alpaca: Download | None) -> Download | None:
    """Yahoo's answer as traded, like Alpaca's. None if it is about another company."""
    traded = as_traded(yahoo)
    if alpaca is None or traded.prices.index.intersection(alpaca.prices.index).empty:
        return traded
    try:
        return as_traded(yahoo, later_splits(traded, alpaca))
    except ValueError:
        return None


def trading_days(prices: pd.DataFrame) -> pd.DataFrame:
    """Sources fill some days without trading with the last price. Those are no prices."""
    return prices[prices["volume"] > 0]


def official(prices: pd.DataFrame, min_auction: float) -> pd.DataFrame:
    """The prices of the opening and the closing auction, instead of the day's first and last trade.

    The first trade is often a small one on another exchange. Without a real opening auction there is no opening price.
    The last trade is close to the closing auction, so it stands in where that one is not listed.
    """
    real = prices["auction_open"] * prices["auction_open_size"] >= min_auction
    return prices.assign(open=prices["auction_open"].where(real), close=prices["auction_close"].fillna(prices["close"]))


def paid(actions: pd.DataFrame, other: Download | None) -> pd.DataFrame:
    """One dividend per day. Alpaca lists some twice, and only the second source can tell them from two real ones.

    Where it cannot help, equal amounts count once, and different ones are added.
    """
    dividends = actions[actions["kind"] == "dividend"]["value"]
    known = other.actions[other.actions["kind"] == "dividend"]["value"].groupby(level=0).sum() if other else {}

    def amount(day: pd.Timestamp, listed: list[float]) -> float:
        options = [sum(set(listed)), max(listed), sum(listed)]
        return min(options, key=lambda option: abs(option - known.get(day, options[0])))
    right = {day: amount(day, list(listed)) for day, listed in dividends.groupby(level=0)}
    table = pd.DataFrame({"kind": "dividend", "value": pd.Series(right, dtype=float)})
    return pd.concat([table, actions[actions["kind"] != "dividend"]]).rename_axis("date").sort_index(kind="stable")
