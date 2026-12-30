"""From what a strategy wants to the weights of its two books (specification, The portfolio)."""

import numpy as np
import pandas as pd

from ..config import Portfolio, Settings
from ..features.pca_residuals import Factors
from ..ingestion.securities import company_of, sectors


def hedged(wanted: np.ndarray, loadings: np.ndarray, risk: np.ndarray) -> np.ndarray:
    """The nearest weights without factor exposure and with equal sides. risk: the daily volatility of each stock."""
    basis = np.linalg.qr(np.column_stack([loadings, np.ones(len(risk))]) / risk[:, None])[0]
    return wanted - basis @ (basis.T @ (wanted * risk)) / risk


def limited(weights: np.ndarray, company: np.ndarray, rules: Portfolio) -> np.ndarray:
    """The whole book gets smaller until every limit holds. Cutting a single stock would break the hedge."""
    largest = np.bincount(company, np.abs(weights), minlength=1).max()
    return weights / max(1, np.abs(weights).sum() / rules.max_gross, largest / rules.max_weight)


def places(side: np.ndarray, before: np.ndarray, strength: np.ndarray, company: np.ndarray, count: int) -> np.ndarray:
    """Which stocks get a place: those that had one on the same side, and then the strongest. before: their old side."""
    order = np.lexsort([-strength, side != before])
    order = order[side[order] != 0]
    return order[np.sort(np.unique(company[order], return_index=True)[1])][:count]


def books(wanted: pd.DataFrame, strength: pd.DataFrame, stocks: pd.DataFrame, factors: dict[pd.Period, Factors],
          settings: Settings) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The weights of the full and of the small book, by day and company, as decided after that day's close.

    wanted: above zero for long, below zero for short. strength: of the signal behind it. stocks: which can be held.
    """
    rules, columns, months = settings.portfolio, wanted.columns, wanted.index.to_period("M")
    sizes, strong = (table.reindex_like(wanted).fillna(0).to_numpy(float) for table in (wanted, strength))
    can, company = stocks.reindex_like(wanted).eq(True).to_numpy(), pd.factorize(company_of(columns))[0]
    full, small, before = np.zeros(wanted.shape), np.zeros(wanted.shape), np.zeros(len(columns))
    for month in months.unique():
        fit = factors[month]
        fitted = np.array([columns.get_loc(security) for security in fit.risk.index])
        loadings, risk = fit.loadings.loc[fit.risk.index].to_numpy(), fit.risk.to_numpy()
        for day in np.flatnonzero(months == month):
            here = can[day, fitted]
            stock, b, sigma, size = fitted[here], loadings[here], risk[here], sizes[day, fitted[here]]
            full[day, stock] = limited(hedged(size / (np.abs(size).sum() or 1), b, sigma), company[stock], rules)
            few = places(np.sign(size), before[stock], strong[day, stock], company[stock], rules.stocks)
            mine, side = stock[few], np.sign(size[few])
            small[day, mine] = limited(hedged(side / rules.stocks, b[few], sigma[few]), company[mine], rules)
            before = np.zeros(len(columns))
            before[mine] = side
    return tuple(pd.DataFrame(book, wanted.index, columns) for book in (full, small))


def exposures(weights: pd.DataFrame, factors: dict[pd.Period, Factors]) -> pd.DataFrame:
    """By day, as shares of the book: its total and net exposure, the largest one to a company and to a factor, the
    number of stocks, and the net exposure to each sector."""
    size, factor = weights.abs(), []
    for month, days in weights.groupby(weights.index.to_period("M")):
        loadings = factors[month].loadings
        factor.append((days[loadings.index] @ loadings).abs().max(axis=1))
    return pd.DataFrame({
        "total": size.sum(axis=1), "net": weights.sum(axis=1), "factor": pd.concat(factor),
        "company": size.T.groupby(company_of(weights.columns)).sum().max(), "stocks": (size > 1e-9).sum(axis=1),
    }).join(weights.T.groupby(sectors()).sum().T)
