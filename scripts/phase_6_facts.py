"""Two facts for Phase 6: how often the early stop lets a signal pass (D15), and how many examples there are (D18).

    python scripts/phase_6_facts.py ID [--log]          # about a minute
"""

import sys
from dataclasses import replace

import numpy as np
import pandas as pd
from mean_reversion import SETTINGS, ranking

from sharpee.evaluation.metrics import average, interval
from sharpee.features.ou_fit import plain_fit, s_score
from sharpee.features.pca_residuals import monthly_factors, residuals
from sharpee.preprocessing.returns import night_returns, signal_returns, trade_returns
from sharpee.preprocessing.universe import choose, load
from sharpee.registry import INDEX_MEMBERS, POINT_IN_TIME, new_run

TESTS, PERIODS = SETTINGS.evaluation, 2000
TRAIN, JUDGE = (slice(pd.Timestamp(first, 1, 1), pd.Timestamp(last, 12, 31))
                for first, last in (TESTS.folds[0].train, TESTS.folds[0].validate))


def measure(prices: pd.DataFrame, actions: pd.DataFrame) -> dict:
    prices, actions = (table[table["date"] <= JUDGE.stop] for table in (prices, actions))         # then come test years
    chosen = choose(prices, POINT_IN_TIME, SETTINGS, before=SETTINGS.strategies.ou.window)
    factors = monthly_factors(signal_returns(prices, actions), chosen, SETTINGS)
    left, trades, nights = (residuals(make(prices, actions), factors)
                            for make in (signal_returns, trade_returns, night_returns))
    few, members = (who.reindex(index=left.index, columns=left.columns, fill_value=False)
                    for who in (chosen, choose(prices, INDEX_MEMBERS, SETTINGS)))
    days = left.loc[TRAIN].index[:-TESTS.gap_days]
    complete = (plain_fit(left, SETTINGS).notna() & trades.notna()).loc[days]
    examples = {name: int((complete & who.loc[days]).sum().sum())
                for name, who in (("the 100", few), ("members", members))}

    signal = -s_score(left, SETTINGS).fillna(0).where(members)
    strong = ranking(signal, nights.shift(-1)).loc[JUDGE].mean()
    later = ranking(signal, trades).loc[JUDGE].dropna().to_numpy()
    # Other pairs of years with the same ups and downs, but without a signal
    block, size = TESTS.bootstrap_block_days, (PERIODS, -(-len(later) // TESTS.bootstrap_block_days), 1)
    starts = np.random.default_rng(TESTS.seeds[0]).integers(0, len(later) - block + 1, size)
    periods = (later - later.mean())[(starts + np.arange(block)).reshape(PERIODS, -1)[:, :len(later)]]
    passes = {}
    for confidence in (0.95, 0.80):
        tests = replace(TESTS, confidence=confidence, bootstrap_samples=1000)
        low = np.array([interval(pd.Series(period), average, tests)[1] for period in periods])
        passes[str(confidence)] = {what: float((low + strength > 0).mean())
                                   for what, strength in (("strong", strong), ("half", strong / 2), ("none", 0))}
    return {"examples": examples, "first_night": float(strong), "days": len(later), "passes": passes}


if __name__ == "__main__":
    market = load(sys.argv[1], INDEX_MEMBERS)
    data = market.data.prices, market.data.actions
    if "--log" not in sys.argv:
        print(measure(*data))
    else:
        with new_run("check", model="early-stop", data=market, first=TRAIN.start.date(), last=JUDGE.stop.date(),
                     seed=TESTS.seeds[0], note="How often the early stop lets a signal pass, and the examples") as run:
            found = measure(*data)
            run.metrics(**found)
            print(found)
