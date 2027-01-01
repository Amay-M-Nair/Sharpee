import numpy as np

from ..config import CostLevels

KINDS = ("commission", "spread", "slippage", "impact", "borrowing", "financing")


def paid(trades: np.ndarray, held: np.ndarray, level: CostLevels) -> np.ndarray:
    """What it costs to trade a book and to hold it until the next opening, for each kind, as shares of its money."""
    traded, short, borrowed = np.abs(trades).sum(), -held[held < 0].sum(), max(0, np.abs(held).sum() - 1)
    return np.array([traded * level.commission_bps / 10_000, traded * level.spread_bps / 10_000,
                     traded * level.slippage_bps / 10_000, traded * level.impact_bps / 10_000,
                     short * level.borrow_per_year / 252, borrowed * level.financing_per_year / 252])
