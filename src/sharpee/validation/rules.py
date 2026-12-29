"""What is done about the known faults of both sources. A price that cannot be trusted is left out, never guessed."""

from functools import cache

import pandas as pd

from ..config import CONFIGS
from ..ingestion.alpaca import Alpaca
from ..ingestion.provider import DAY, Download
from ..ingestion.tables import as_traded, is_split, later_splits
from .calendar import sessions

TABLE = CONFIGS / "corporate_actions.csv"
TAXED = (0.75, 0.85)                 # what is left of an Irish and a Dutch dividend after tax
WEEK = pd.Timedelta(days=7)


@cache
def looked_up() -> pd.DataFrame:
    """What no source has right: corporate actions, what the shares of companies that left brought, and wrong closes."""
    return pd.read_csv(TABLE, encoding="utf-8").astype({"date": DAY}).set_index("date")


def clean(alpaca: Download | None, yahoo: Download | None, own: pd.DataFrame,
          min_auction: float) -> tuple[Download, Download | None]:
    """One company's prices and corporate actions after the rules, and Yahoo's answer as traded, to compare.

    Before Alpaca's first day, everything comes from Yahoo. Those years have no official opening price.
    own: the company's rows of our table, which overrule both sources.
    """
    other = comparable(yahoo, alpaca) if yahoo else None
    parts = [alpaca] if alpaca else []
    if other and meet(other, alpaca):
        begins = pd.Timestamp(Alpaca.first_day)
        parts.insert(0, Download(*(table[table.index < begins] for table in (other.prices, other.actions))))
    prices, actions = (pd.concat(tables) for tables in zip(*((p.prices, p.actions) for p in parts), strict=True))
    prices, corrected = official(trading_days(prices), min_auction), own["kind"] == "close"
    prices["close"] = own[corrected]["value"].reindex(prices.index).fillna(prices["close"])
    return Download(prices, settle(actions, other, own[~corrected], prices["close"])), other


def comparable(yahoo: Download, alpaca: Download | None) -> Download | None:
    """Yahoo's answer as traded, like Alpaca's. None if it is about another company."""
    traded = as_traded(yahoo)
    if alpaca is None or traded.prices.index.intersection(alpaca.prices.index).empty:
        return traded
    try:
        return as_traded(yahoo, later_splits(traded, alpaca))
    except ValueError:
        return None


def meet(yahoo: Download, alpaca: Download | None) -> bool:
    """Do both have the same company where Yahoo's years end? Its Johnson Controls is Tyco until 2016."""
    ratio = (yahoo.prices["close"] / alpaca.prices["close"]).dropna().head(20) if alpaca else pd.Series(dtype=float)
    return ratio.empty or abs(ratio.median() - 1) < 0.005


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


def settle(listed: pd.DataFrame, other: Download | None, own: pd.DataFrame, close: pd.Series) -> pd.DataFrame:
    """One list of corporate actions. A row of our own table replaces what the sources say about that day."""
    theirs = other.actions if other else listed.iloc[:0]
    found = pd.concat([paid(listed, theirs), divided(listed, theirs, close)])
    found = found[(found.index >= close.index[0]) & (found.index <= close.index[-1])]
    found["source"] = found["source"].mask(found.index < pd.Timestamp(Alpaca.first_day), "yfinance")
    ours, known = (list(zip(table.index, table["kind"] == "dividend", strict=True)) for table in (own, found))
    found = found[[day not in ours for day in known]]
    nothing = own["value"] == own["kind"].map({"dividend": 0, "spin_off": 0, "split": 1})
    own = own[~nothing][["kind", "value"]].assign(source="own")
    return pd.concat([found, own]).rename_axis("date").sort_index(kind="stable")


def paid(listed: pd.DataFrame, theirs: pd.DataFrame) -> pd.DataFrame:
    """One dividend per day. Alpaca lists some twice, and only Yahoo can tell them from two real ones.

    Where it cannot help, equal amounts count once, and different ones are added. Its own amount counts where Alpaca
    has only what is left after tax, or nothing at all.
    """
    dividends, known = (table[table["kind"] == "dividend"]["value"].groupby(level=0) for table in (listed, theirs))
    known, right = known.sum(), {}
    for day, values in dividends:
        options = [sum(set(values)), max(values), sum(values)]
        real = known.get(day, options[0])
        amount = min(options, key=lambda option: abs(option - real))
        taxed = any(abs(amount / real - share) < 0.002 for share in TAXED)      # Yahoo rounds some
        right[day] = (real, "yfinance") if taxed else (amount, "alpaca")
    days = list(right)
    for day, amount in known.items():
        if not any(abs(day - mine) <= WEEK for mine in days):
            right[day] = (amount, "yfinance")
    return _table((day, "dividend", *found) for day, found in right.items())


def divided(listed: pd.DataFrame, theirs: pd.DataFrame, close: pd.Series) -> pd.DataFrame:
    """Splits in shares, and spin-offs in dollars. Yahoo's list is better, so Alpaca's only fills its gaps.

    Both list spin-offs as splits with odd ratios, the price with the new company divided by the price without it.
    Alpaca also lists some by the number of new shares alone. Their value stays unknown.
    """
    mine, theirs = (table[table["kind"] == "split"]["value"].groupby(level=0).prod() for table in (listed, theirs))
    found = []
    for day, ratio in theirs.combine_first(mine).items():
        source, before = "yfinance" if day in theirs.index else "alpaca", close[close.index < day].dropna()
        if is_split(ratio) or ratio < 1:
            found.append((day, "split", ratio, source))
        elif len(before):
            found.append((day, "spin_off", round(before.iloc[-1] * (1 - 1 / ratio), 4), source))
    unknown = listed.index[listed["kind"] == "spin_off"].difference(theirs.index.union(mine.index))
    return _table([*found, *((day, "spin_off", float("nan"), "alpaca") for day in unknown)])


def _table(rows) -> pd.DataFrame:
    table = pd.DataFrame(rows, columns=["date", "kind", "value", "source"])
    return table.astype({"date": DAY, "kind": "str", "value": float, "source": "str"}).set_index("date")


def assume_loss(data: Download, loss: float) -> Download:
    """For a company that left the market, when nobody has looked up what its shares brought."""
    close = data.prices["close"].dropna()
    day = sessions(close.index[-1], close.index[-1] + 2 * WEEK)[1]
    final = _table([(day, "final", close.iloc[-1] * (1 + loss), "assumed")])
    return Download(data.prices, pd.concat([data.actions, final]))
