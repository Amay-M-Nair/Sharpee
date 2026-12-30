"""Do the hedge and the limits hold on real prices, and what are the two books of OU made of? (5.1)

    python scripts/count_books.py DATASET ALPACA_ID [--log]          # half a minute. No return of a position is used
"""

import sys

import numpy as np
import pandas as pd

from sharpee.config import load_settings
from sharpee.features.ou_fit import s_score
from sharpee.features.pca_residuals import monthly_factors, residuals
from sharpee.ingestion.securities import company_of, sectors
from sharpee.ingestion.snapshots import open_snapshot
from sharpee.portfolio.construction import books, exposures
from sharpee.preprocessing.returns import signal_returns
from sharpee.preprocessing.universe import choose, load, tradable
from sharpee.registry import POINT_IN_TIME, new_run
from sharpee.strategies.ou import positions

SETTINGS = load_settings()
RULES, GATE, MONEY = SETTINGS.portfolio, SETTINGS.gates.mean_reversion, SETTINGS.costs.book_size
FIRST, JUDGED, LAST = map(pd.Timestamp, (SETTINGS.data.first_decision_date, GATE.first_day, GATE.last_day))


def spread(values: pd.Series) -> list[float]:
    """The lowest, the lowest 5%, the middle, the highest 5% and the highest."""
    return values.quantile([0, 0.05, 0.5, 0.95, 1]).tolist()


def usual(prices: pd.DataFrame, price: str, shares: str, can: pd.DataFrame) -> pd.DataFrame:
    """The dollars usually traded in the stocks that can be held, by the same median as for the universe."""
    table = prices.assign(dollars=prices[price] * prices[shares])
    table = table.pivot(index="date", columns="security", values="dollars")
    return table.rolling(SETTINGS.data.dollar_volume_days, min_periods=1).median().where(can).loc[JUDGED:]


def describe(book: pd.DataFrame, wanted: pd.DataFrame, factors: dict, dollars: dict) -> dict:
    """The exposures of every day since 2016, and what the book is made of since April 2017."""
    every, inside = exposures(book, factors), book.abs() > 1e-9
    now, held, new = every.loc[JUDGED:], inside.loc[JUDGED:], (inside & ~inside.shift(fill_value=False)).loc[JUDGED:]
    side, trades = np.sign(wanted).loc[JUDGED:].where(held, 0), book.diff().abs().loc[JUDGED:]
    weights, sector = book.loc[JUDGED:], now[[*sectors().unique()]]
    alike = (weights * side).sum(axis=1) / np.sqrt((weights**2).sum(axis=1) * (side**2).sum(axis=1))
    return {
        "days_checked": len(every), "largest_net": every["net"].abs().max(), "largest_factor": every["factor"].max(),
        "largest_total": every["total"].max(), "largest_company": every["company"].max(),
        "invested": spread(now["total"]), "days_fully_invested": (now["total"] > RULES.max_gross - 1e-9).mean(),
        "days_at_the_company_limit": (now["company"] > RULES.max_weight - 1e-9).mean(), "stocks": spread(now["stocks"]),
        "traded_a_day": trades.sum(axis=1).mean(), "new_stocks_a_day": new.sum(axis=1).mean(),
        "held_on_the_other_side": (weights * side < 0).sum(axis=1).mean(), "follows_the_signal": alike.mean(),
        "largest_sector": spread(sector.abs().max(axis=1)), "sectors": {name: spread(sector[name]) for name in sector},
        "trades_of_usual": {
            what: (trades * MONEY / table).where(trades > 1e-9).stack().quantile([0.5, 0.99, 1]).tolist()
            for what, table in dollars.items()}}


def count(prices: pd.DataFrame, actions: pd.DataFrame, raw: pd.DataFrame) -> dict:
    chosen = choose(prices, POINT_IN_TIME, SETTINGS, before=SETTINGS.strategies.ou.window)
    signals = signal_returns(prices, actions)
    factors = monthly_factors(signals, chosen, SETTINGS)
    score = s_score(residuals(signals, factors), SETTINGS).loc[FIRST:]
    can = tradable(chosen, prices).loc[FIRST:].reindex_like(score).eq(True)
    wanted = positions(score, chosen, SETTINGS)
    both = books(wanted, score.abs(), can, factors, SETTINGS)
    if any((book.where(~can, 0) != 0).any(axis=None) for book in both):
        raise SystemExit("a stock that cannot be held is in a book")
    wanted = wanted.where(can, 0)
    each = (wanted != 0).T.groupby(company_of(wanted.columns)).any().sum().loc[JUDGED:]
    dollars = {"day": usual(prices, "close", "volume", can),
               "opening auction": usual(raw, "auction_open", "auction_open_size", can)}
    least = {what: table.min().min() for what, table in dollars.items()}
    return {
        "companies_wanted": spread(each), "days_with_empty_places": (each < RULES.stocks).mean(),
        "days_with_both_alphabets": (wanted.loc[JUDGED:, ["GOOG", "GOOGL"]] != 0).all(axis=1).mean(),
        "least_dollars": least, "largest_possible_trade_of_it": {
            what: 2 * RULES.max_weight * MONEY / value for what, value in least.items()},
        **{name: describe(book, wanted, factors, dollars) for name, book in zip(("full", "small"), both, strict=True)}}


def show(found: dict, before: str = ""):
    for name, value in found.items():
        if isinstance(value, dict):
            show(value, f"{before}{name}: ")
        else:
            values = value if isinstance(value, list) else [value]
            print(f"{before}{name}: " + ", ".join(f"{number:,.4g}" for number in values))


def main():
    market = load(sys.argv[1], POINT_IN_TIME)
    tables = (market.data.prices, market.data.actions, open_snapshot(sys.argv[2]).prices)
    prices, actions, raw = (table[table["date"] <= LAST] for table in tables)
    if "--log" not in sys.argv:
        show(count(prices, actions, raw))
        return
    with new_run("check", model="books", data=market, first=FIRST.date(), last=GATE.last_day,
                 note="Exposures, limits and counts of the two books of OU, without any return of a position") as run:
        found = count(prices, actions, raw)
        run.metrics(**found)
        show(found)


if __name__ == "__main__":
    main()
