"""Store the stocks of the feasibility test in the form of 1.3, and compare the two sources field by field.

    python scripts/store_sample.py          # from the downloads of run 4. Nothing is asked again
    python scripts/store_sample.py --log    # and record the run, with the two tables

Once both sources are as traded, every field means the same in both, so they should agree on nearly every day.
"""

import sys

import pandas as pd

from sharpee.ingestion import Download
from sharpee.ingestion.securities import security_on
from sharpee.ingestion.tables import as_traded, later_splits, problems, stored
from sharpee.registry import new_run, open_run

SAMPLE = 4                                       # the run of scripts/feasibility.py with both sources
SPLIT_ADJUSTED = {"yfinance": True, "alpaca": False}
FIELDS = ["open", "high", "low", "close", "volume"]


def downloads() -> dict[str, dict[str, Download]]:
    """symbol -> source -> what that source had."""
    run, found = open_run(SAMPLE), {}
    prices, actions = run.table("prices"), run.table("actions")
    for (source, symbol), rows in prices.groupby(["source", "symbol"]):
        mine = actions[(actions["source"] == source) & (actions["symbol"] == symbol)]
        found.setdefault(symbol, {})[source] = Download(
            rows.drop(columns=["source", "symbol"]), mine.drop(columns=["source", "symbol"]))
    return found


def store(found: dict[str, dict[str, Download]]) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, float]]:
    """The two tables, and the splits after 2025 that were already in a source's prices."""
    prices, actions, later = [], [], {}
    for symbol, sources in found.items():
        for source, download in sources.items():
            security = security_on(symbol, download.prices.index[-1].date())
            if security != symbol and security in found:
                continue                         # FB, which is already there as META
            if SPLIT_ADJUSTED[source]:
                later[security] = later_splits(as_traded(download), sources["alpaca"])
                download = as_traded(download, later[security])
            rows = stored(security, source, download)
            prices.append(rows[0])
            actions.append(rows[1])
    prices, actions = pd.concat(prices, ignore_index=True), pd.concat(actions, ignore_index=True)
    if found := problems(prices, actions):
        raise SystemExit("; ".join(found))
    return prices, actions, later


def agreement(prices: pd.DataFrame, actions: pd.DataFrame) -> dict[str, float]:
    """How often the two sources say the same, on the days that both have. Prices within 0.1%, volume within 10%."""
    table = prices.set_index(["security", "date"])
    one, other = (table[table["source"] == source][FIELDS] for source in SPLIT_ADJUSTED)
    apart = (one / other - 1).dropna().abs()
    result = {field: float((apart[field] < (0.1 if field == "volume" else 0.001)).mean()) for field in FIELDS}
    both = set(prices[prices["source"] == "yfinance"]["security"])
    start = prices[prices["source"] == "alpaca"]["date"].min()
    for kind in ("dividend", "split"):
        rows = actions[(actions["kind"] == kind) & actions["security"].isin(both) & (actions["date"] >= start)]
        table = rows.pivot_table(index=["security", "date"], columns="source", values="value", aggfunc="sum")
        same = (table["yfinance"] - table["alpaca"]).abs() < 0.0051          # one of them rounds to cents
        result[f"{kind}s"], result[f"same_{kind}s"] = len(table), int(same.sum())
    return result


def measure() -> tuple[dict, pd.DataFrame, pd.DataFrame]:
    prices, actions, later = store(downloads())
    result = {"companies": prices["security"].nunique(), "price_rows": len(prices), "action_rows": len(actions),
              "splits_after_2025": sum(factor != 1 for factor in later.values()), **agreement(prices, actions)}
    for name, value in result.items():
        print(f"{name:18} {value:.2%}" if isinstance(value, float) else f"{name:18} {value:,}")
    return result, prices, actions


def main(args: list[str]):
    if "--log" not in args:
        measure()
        return
    sample = open_run(SAMPLE).start
    with new_run("check", model="stored-form", dataset=sample["dataset"], universe="sample",
                 first=pd.Timestamp(sample["first"]).date(), last=pd.Timestamp(sample["last"]).date(),
                 note=f"The downloads of run {SAMPLE} in the form of 1.3: as traded, and with permanent IDs") as run:
        result, prices, actions = measure()
        run.metrics(**result)
        run.save_table("prices", prices)
        run.save_table("actions", actions)
    print(f"logged as run {run.name}")


if __name__ == "__main__":
    main(sys.argv[1:])
