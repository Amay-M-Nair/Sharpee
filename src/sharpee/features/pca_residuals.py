"""What stocks have in common, and what is left of their returns without it (specification, Factors and residuals)."""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from ..config import Settings


@dataclass(frozen=True)
class Factors:
    vectors: pd.DataFrame                  # V, by stock in the PCA and factor
    weights: pd.DataFrame                  # Q
    loadings: pd.DataFrame                 # B, by company and factor
    shares: np.ndarray                     # of all eigenvalues in the variance, the largest first
    risk: pd.Series                        # σ, by stock in the PCA


def factor_model(window: pd.DataFrame, chosen: list[str], settings: Settings) -> Factors:
    """window: the returns to learn from, by day and company."""
    known = window.loc[:, window.notna().mean() >= settings.data.min_history].fillna(0)
    stocks = known.loc[:, known.columns.isin(chosen)]
    risk = stocks.std() if settings.pca.matrix == "correlation" else pd.Series(1.0, stocks.columns)
    x = ((stocks - stocks.mean()) / risk).to_numpy()
    values, vectors = np.linalg.eigh(shrunk(x) if settings.pca.shrinkage else x.T @ x)
    vectors = vectors[:, :-settings.pca.factors - 1:-1]                # the largest eigenvalues come last
    vectors = pd.DataFrame(vectors * np.where(vectors.sum(0) < 0, -1, 1), stocks.columns)
    weights = vectors.div(risk, axis=0)
    design = np.column_stack([np.ones(len(known)), stocks @ weights])
    slopes = np.linalg.lstsq(design, known.to_numpy(), rcond=None)[0][1:]
    return Factors(vectors, weights, pd.DataFrame(slopes.T, known.columns), values[::-1] / values.sum(), risk)


def shrunk(x: np.ndarray) -> np.ndarray:
    """The covariances, moved toward equal correlations (Ledoit and Wolf, 2004). x: returns minus their averages."""
    days, stocks = len(x) - 1, x.shape[1]
    sample = x.T @ x / days
    spread = np.sqrt(np.diag(sample))
    scale = np.outer(spread, spread)
    average = ((sample / scale).sum() - stocks) / (stocks * (stocks - 1))
    target = average * scale + (1 - average) * np.diag(spread**2)
    error = (x**2).T @ x**2 / days - sample**2                         # how uncertain each covariance is
    common = (x**3).T @ x / days - spread[:, None]**2 * sample
    common *= average * spread / spread[:, None]                       # the part of it that the target has as well
    share = (error - common)[~np.eye(stocks, dtype=bool)].sum() / ((sample - target)**2).sum() / days
    return sample + np.clip(share, 0, 1) * (target - sample)


def overlap(one: Factors, other: Factors) -> float:
    """The share of the factor space that two fits have in common, on the stocks of both."""
    stocks = one.vectors.index.intersection(other.vectors.index)
    a, b = (np.linalg.qr(fit.vectors.loc[stocks])[0] for fit in (one, other))
    return ((a.T @ b)**2).sum() / a.shape[1]


def monthly_factors(returns: pd.DataFrame, chosen: pd.DataFrame, settings: Settings) -> dict[pd.Period, Factors]:
    """The fit of each month, which has seen none of its days. chosen: the stocks of each month, by day and company."""
    found = {}
    for month, days in chosen.groupby(chosen.index.to_period("M")):
        end = returns.index.searchsorted(month.start_time)
        if days.iloc[0].any():
            window = returns.iloc[end - settings.pca.window:end]
            found[month] = factor_model(window, days.columns[days.iloc[0]], settings)
    return found


def residuals(returns: pd.DataFrame, factors: dict[pd.Period, Factors]) -> pd.DataFrame:
    """Each day's residuals, from the fit of its own month."""
    found = []
    for month, days in returns.groupby(returns.index.to_period("M")):
        if fit := factors.get(month):
            shared = days[fit.weights.index].fillna(0) @ fit.weights
            found.append(days - shared @ fit.loadings.T)
    return pd.concat(found).reindex(columns=returns.columns)
