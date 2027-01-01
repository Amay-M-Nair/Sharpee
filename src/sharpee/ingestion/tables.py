from fractions import Fraction

import numpy as np
import pandas as pd

from .provider import DAY, Download
from .provider import PRICES as COLUMNS

PRICES = {"security": "str", "date": DAY, **dict.fromkeys(COLUMNS, "float64"), "source": "str"}
ACTIONS = {"security": "str", "date": DAY, "kind": "str", "value": "float64", "source": "str"}


def nearest_split(ratio: float) -> float:
    """The closest ratio of small whole numbers, such as 4 for 1, 3 for 2 or 1 for 8."""
    return float(Fraction(ratio).limit_denominator(10)) if ratio >= 1 else 1 / nearest_split(1 / ratio)


def is_split(ratio: float) -> bool:
    """Yahoo lists spin-offs among the splits, as factors such as 1.054, which no real split has."""
    return bool(abs(nearest_split(ratio) / ratio - 1) < 1e-6)


def as_traded(download: Download, later: float = 1.0) -> Download:
    """Undo what a source like Yahoo did for each split and spin-off after a day. later: those after the last day."""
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
    """The factor for splits and spin-offs after the last open day. We must not ask for them, but on the last open days
    the two sources are exactly this factor apart. adjusted has to be as_traded already.
    """
    ratio = (traded.prices["close"] / adjusted.prices["close"]).dropna().tail(20)
    if ratio.empty:
        raise ValueError("the two sources have no day in common")
    factor = float(ratio.median())
    if ((ratio / factor - 1).abs() > 0.002).sum() > 2:
        raise ValueError(f"the two sources do not move together on the last {len(ratio)} days")
    exact = nearest_split(factor)
    return exact if abs(exact / factor - 1) < 0.002 else round(factor, 3)     # Yahoo's factors have three decimals


def rows(security: str, source: str, download: Download) -> tuple[pd.DataFrame, pd.DataFrame]:
    prices, actions = (
        table.rename_axis("date").reset_index().assign(security=security, source=source)[list(form)].astype(form)
        for table, form in ((download.prices, PRICES), (download.actions, ACTIONS)))
    return prices, actions
