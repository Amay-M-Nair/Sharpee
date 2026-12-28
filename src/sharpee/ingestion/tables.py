"""The form in which prices and corporate actions are stored, whatever source they come from (1.3).

    prices, actions = stored("TWTR-2022", "alpaca", download)

Everything is as traded: the dollars and shares that people saw on that day. A source that adjusts the past for later
splits is put back first, with as_traded. Prices and corporate actions stay in separate tables, so that nobody has to
guess what a price already contains.
"""

from fractions import Fraction

import numpy as np
import pandas as pd

from ..config import LAST_OPEN_DATE
from .provider import DAY, Download
from .securities import FUNDS, members

PRICES = {"security": "str", "date": DAY, "open": "float64", "high": "float64", "low": "float64", "close": "float64",
          "volume": "float64", "adj_close": "float64", "source": "str"}
ACTIONS = {"security": "str", "date": DAY, "kind": "str", "value": "float64", "source": "str"}
KINDS = {
    "dividend": "dollars per share, as paid",
    "split": "new shares per old share",
    "spin_off": "shares of the new company per share",
    "spin_off_factor": "the price with the new company, divided by the price without it",
}


def nearest_split(ratio: float) -> float:
    """The closest ratio of small whole numbers, such as 4 for 1, 3 for 2 or 1 for 8."""
    return float(Fraction(ratio).limit_denominator(10)) if ratio >= 1 else 1 / nearest_split(1 / ratio)


def is_split(ratio: float) -> bool:
    """Yahoo lists spin-offs among the splits, but as factors such as 1.054, which no real split has."""
    return bool(abs(nearest_split(ratio) / ratio - 1) < 1e-6)


def as_traded(download: Download, later: float = 1.0) -> Download:
    """Take back every split and spin-off that came after each day. Only for sources with split_adjusted.

    Such a source divides prices and dividends by the ratio, and multiplies the volume by it.
    later: those after the last day asked for, all together. They are in the numbers as well. later_splits finds them.
    """
    prices, actions = download.prices.copy(), download.actions.copy()

    def factor(days: pd.DatetimeIndex) -> np.ndarray:
        product = np.full(len(days), later)
        for day, ratio in actions[actions["kind"] == "split"]["value"].items():
            product[days < day] *= ratio
        return product

    for column in ("open", "high", "low", "close"):
        prices[column] = (prices[column] * factor(prices.index)).round(4)
    prices["volume"] /= factor(prices.index)
    paid = actions["kind"] == "dividend"
    actions.loc[paid, "value"] *= factor(actions.index[paid])
    return Download(prices, actions)


def later_splits(adjusted: Download, traded: Download) -> float:
    """What a split-adjusted source has divided its prices by because of splits and spin-offs after the last day.

    We must not ask for those of 2026. But the last open days give them away: there, the two sources are exactly this
    factor apart. The adjusted download has to be as_traded already, except for it.
    """
    ratio = (traded.prices["close"] / adjusted.prices["close"]).dropna().tail(20)
    if ratio.empty:
        raise ValueError("the two sources have no day in common")
    factor = float(ratio.median())
    if ((ratio / factor - 1).abs() > 0.002).sum() > 2:                        # single wrong prices do happen
        raise ValueError(f"the two sources do not move together on the last {len(ratio)} days")
    exact = nearest_split(factor)
    return exact if abs(exact / factor - 1) < 0.002 else round(factor, 3)     # Yahoo's own factors have three decimals


def stored(security: str, source: str, download: Download) -> tuple[pd.DataFrame, pd.DataFrame]:
    """One company's rows of the two tables. The download has to be as traded."""
    actions = download.actions.copy()
    odd = (actions["kind"] == "split") & ~actions["value"].map(is_split).astype(bool)
    actions["kind"] = actions["kind"].mask(odd, "spin_off_factor")
    prices, actions = (
        table.rename_axis("date").reset_index().assign(security=security, source=source)[list(form)].astype(form)
        for table, form in ((download.prices, PRICES), (actions, ACTIONS)))
    return prices, actions


def problems(prices: pd.DataFrame, actions: pd.DataFrame) -> list[str]:
    """Where the two tables break this form. Whether the prices make sense is checked later, in 2.2."""
    found = []
    for name, table, form in (("prices", prices, PRICES), ("actions", actions, ACTIONS)):
        have = {column: str(kind) for column, kind in table.dtypes.items()}
        if have != form:
            found.append(f"the {name} have the columns {have}")
    if found:
        return found
    known = {*members()["security"], *FUNDS}
    for name, table in (("prices", prices), ("actions", actions)):
        if unknown := set(table["security"]) - known:
            found.append(f"the {name} have companies without an ID: {', '.join(sorted(unknown))}")
        if (table["date"] > pd.Timestamp(LAST_OPEN_DATE)).any():
            found.append(f"the {name} have days after {LAST_OPEN_DATE}")
        if table["date"].isna().any():
            found.append(f"the {name} have a row without a day")
    if prices.duplicated(["security", "date", "source"]).any():
        found.append("a company has two prices from one source on one day")
    if actions.duplicated().any():
        found.append("a corporate action appears twice")
    if unknown := set(actions["kind"]) - set(KINDS):
        found.append(f"unknown kind of action: {', '.join(sorted(unknown))}")
    if not (actions["value"] > 0).all():
        found.append("an action has no positive value")
    return found
