"""How often is there no opening price for a trade, and how far off is the hedge then? For the two books of OU (5.2).

    python scripts/count_fills.py DATASET [--log]          # half a minute. All returns are 0, so there is no profit
"""

import sys

import numpy as np
import pandas as pd

from sharpee.backtesting.engine import backtest
from sharpee.config import load_settings
from sharpee.features.ou_fit import s_score
from sharpee.features.pca_residuals import monthly_factors, residuals
from sharpee.portfolio.construction import books, exposures
from sharpee.preprocessing.returns import night_returns, openings, signal_returns
from sharpee.preprocessing.universe import choose, load, tradable
from sharpee.registry import POINT_IN_TIME, new_run
from sharpee.strategies.ou import positions

SETTINGS = load_settings()
FIRST, LAST = pd.Timestamp(SETTINGS.data.first_decision_date), pd.Timestamp(SETTINGS.gates.mean_reversion.last_day)


def factor_risk(book: pd.DataFrame, signals: pd.DataFrame, factors: dict) -> pd.Series:
    """By day: how much the factors move the book in a year, by the days before the fit."""
    found = []
    for month, days in book.groupby(book.index.to_period("M")):
        fit, end = factors[month], signals.index.searchsorted(month.start_time)
        window = signals.iloc[end - SETTINGS.pca.window:end][fit.weights.index].fillna(0) @ fit.weights
        found.append((window @ (days[fit.loadings.index] @ fit.loadings).T).std() * np.sqrt(252))
    return pd.concat(found)


def count(prices: pd.DataFrame, actions: pd.DataFrame) -> dict:
    chosen = choose(prices, POINT_IN_TIME, SETTINGS, before=SETTINGS.strategies.ou.window)
    signals, (opens, moves) = signal_returns(prices, actions), openings(prices, actions)
    factors = monthly_factors(signals, chosen, SETTINGS)
    score, can = s_score(residuals(signals, factors), SETTINGS).loc[FIRST:], tradable(chosen, prices)
    gone = opens[::-1].notna().cummax()[::-1].eq(False)              # no opening any more
    nights = night_returns(prices, actions).where(can).loc[FIRST:].abs().stack()
    found = {"usual_move_of_a_night": nights.median()}
    both = books(positions(score, chosen, SETTINGS), score.abs(), can, factors, SETTINGS)
    for name, book in zip(("full", "small"), both, strict=True):
        result = backtest(book, opens, moves.where(moves.isna(), 0))
        held, wanted = result.held, book.loc[result.held.index, result.held.columns]
        missed = (held - wanted).abs() > 1e-9
        left = missed & gone.loc[result.fills, held.columns].set_axis(held.index)
        off, risk = exposures(held, factors)[missed.any(axis=1)], factor_risk(held, signals, factors)
        found[name] = {
            "days": len(held), "trades": int((result.trades.abs() > 1e-9).sum().sum()),
            "missed": int(missed.sum().sum()),
            "missed_because_the_company_left": int(left.sum().sum()), "days_with_a_missed_trade": len(off),
            "days_with_a_position_that_stays": int(((held.abs() > 1e-9) & missed).any(axis=1).sum()),
            "largest_missed": (held - wanted).abs().max(axis=None),
            "then": {"largest_net": off["net"].abs().max(), "largest_total": off["total"].max(),
                     "largest_company": off["company"].max(), "largest_factor_risk": risk[off.index].max(),
                     "usual_net": off["net"].abs().median(), "usual_factor_risk": risk[off.index].median()},
            "otherwise": {"largest_net": exposures(held, factors)["net"][~missed.any(axis=1)].abs().max(),
                          "largest_factor_risk": risk[~missed.any(axis=1)].max()}}
    return found


def show(found: dict, before: str = ""):
    for name, value in found.items():
        if isinstance(value, dict):
            show(value, f"{before}{name}: ")
        else:
            print(f"{before}{name}: {value:,.4g}")


def main():
    market = load(sys.argv[1], POINT_IN_TIME)
    prices, actions = (table[table["date"] <= LAST] for table in (market.data.prices, market.data.actions))
    if "--log" not in sys.argv:
        show(count(prices, actions))
        return
    with new_run("check", model="engine", data=market, first=FIRST.date(), last=LAST.date(),
                 note="Trades of the two books of OU without an opening price. All returns are 0, so no profit") as run:
        found = count(prices, actions)
        run.metrics(**found)
        show(found)


if __name__ == "__main__":
    main()
