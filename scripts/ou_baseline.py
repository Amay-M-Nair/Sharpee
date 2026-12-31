"""What does OU earn in 2020 and 2021, beside 200 random portfolios? (5.5 and Gate 5. The specification has the rules)

    python scripts/ou_baseline.py ID [--log]          # a few minutes
"""

import os
import re
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")                  # one thread per worker process
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from sharpee.backtesting.engine import Backtest, backtest  # noqa: E402
from sharpee.backtesting.prepare import Prepared, prepare  # noqa: E402
from sharpee.config import ROOT, load_settings  # noqa: E402
from sharpee.evaluation.metrics import interval, sharpe, yearly  # noqa: E402
from sharpee.gates import engine  # noqa: E402
from sharpee.ingestion.securities import sectors  # noqa: E402
from sharpee.portfolio.construction import books, exposures  # noqa: E402
from sharpee.preprocessing.returns import Openings  # noqa: E402
from sharpee.preprocessing.universe import coverage, load  # noqa: E402
from sharpee.registry import POINT_IN_TIME, markdown_table, new_run  # noqa: E402
from sharpee.strategies.ou import signals  # noqa: E402

SETTINGS = load_settings()
TESTS, LEVELS = SETTINGS.evaluation, {"base": SETTINGS.costs.base, **SETTINGS.costs.scenarios}
FIRST, LAST = (pd.Timestamp(year, *day) for year, day in zip(TESTS.folds[0].validate, ((1, 1), (12, 31)), strict=True))
BOTH = {"small": "Small book", "full": "Full book"}
ENGINE_TESTS = ["tests/test_portfolio.py", "tests/test_engine.py", "tests/test_whole_chain.py"]


def both_books(wanted: pd.DataFrame, strength: pd.DataFrame, ready: Prepared) -> dict[str, pd.DataFrame]:
    """The strategy has been running since 2016, but the books are empty at the start of the judged years."""
    full, small = books(wanted.loc[FIRST:LAST], strength.loc[FIRST:LAST], ready.stocks, ready.factors, SETTINGS)
    return {"small": small, "full": full}


def describe(found: Backtest) -> dict:
    """In a year, as shares of the money in the book."""
    def parts(rows=slice(None)) -> dict:
        return {"earned": yearly(found.earned[rows].to_numpy()), "net": yearly(found.net[rows].to_numpy()),
                "costs": (252 * found.costs[rows].mean()).to_dict()}
    return parts() | {
        "days": len(found.net), "volatility": found.net.std() * np.sqrt(252),
        "sharpe_before": interval(found.earned, sharpe, TESTS), "sharpe": interval(found.net, sharpe, TESTS),
        "traded_a_day": found.trades.abs().sum(axis=1).mean(),
        "years": {str(year): parts(found.net.index.year == year) for year in found.net.index.year.unique()}}


def holdings(found: Backtest, ready: Prepared) -> dict:
    """What the book held, and whether it moved with the market."""
    now, days = exposures(found.held, ready.factors), ready.openings.move.index
    after = days[days.get_indexer(found.fills) + 1]
    sector = now[[*sectors().unique()]].abs()
    return {"invested": now["total"].median(), "stocks": now["stocks"].median(),
            "off_balance": int((now["net"].abs() > 1e-9).sum()), "largest_net": now["net"].abs().max(),
            "sector": sector.max(axis=1).median(), "largest_sector": sector.max(axis=None),
            "largest_sector_name": sector.max().idxmax(),
            "with_spy": np.corrcoef(found.earned, ready.openings.move["SPY"].reindex(after))[0, 1]}


def by_month(net: pd.Series) -> list[float]:
    """What $100 have become at the end of each month."""
    money = 100 * (1 + net).cumprod()
    return money.groupby(money.index.to_period("M")).last().round(2).tolist()


def share(ready: Prepared):
    random_books.ready = ready


def random_books(number: int) -> dict[str, dict[str, float]]:
    """The rule of OU on random numbers. For each stock, a coin decides whether both sides are exchanged, because the
    rule holds longs longer than shorts."""
    ready, random = random_books.ready, np.random.default_rng([TESTS.seeds[0], number])
    left = pd.DataFrame(random.normal(size=ready.left.shape), ready.left.index, ready.left.columns)
    wanted, strength = signals(left.where(ready.left.notna()), ready.chosen, SETTINGS)
    wanted *= random.choice([-1, 1], wanted.shape[1])
    found = {name: backtest(book, ready.openings, LEVELS["base"])
             for name, book in both_books(wanted, strength, ready).items()}
    return {name: {"earned": yearly(book.earned.to_numpy()), "net": yearly(book.net.to_numpy())}
            for name, book in found.items()}


def measure(prices: pd.DataFrame, actions: pd.DataFrame) -> dict:
    prices, actions = (table[table["date"] <= LAST] for table in (prices, actions))           # then come test years
    ready = prepare(prices, actions, SETTINGS)
    found = {"ou": {}, "held": {}, "money": {}, "random": {}}
    for name, book in both_books(*signals(ready.left, ready.chosen, SETTINGS), ready).items():
        runs = {scenario: backtest(book, ready.openings, level) for scenario, level in LEVELS.items()}
        found["ou"][name] = {scenario: describe(run) for scenario, run in runs.items()}
        found["held"][name] = holdings(runs["base"], ready)
        found["money"][name] = {scenario: by_month(runs[scenario].net) for scenario in ("free", "base")}
    judged = ready.chosen.loc[FIRST:LAST]
    mine = judged.columns[judged.any()]                              # the others are never in a book, and take time
    few = ready._replace(chosen=ready.chosen[mine], stocks=ready.stocks[mine], left=ready.left[mine],
                         openings=Openings(*(table[mine] for table in ready.openings)))
    with ProcessPoolExecutor(8, initializer=share, initargs=(few,)) as pool:
        drawn = list(pool.map(random_books, range(TESTS.random_books)))
    for name in BOTH:
        found["random"][name] = {what: [book[name][what] for book in drawn] for what in ("earned", "net")}
    years = coverage(prices, SETTINGS).loc[FIRST.year - 1:]
    return found | {"coverage": {str(year): round(part, 4) for year, part in years.items()}}


def engine_tests() -> dict[str, int]:
    done = subprocess.run([sys.executable, "-m", "pytest", "-q", "--tb=no", *ENGINE_TESTS], cwd=ROOT, check=False,
                          capture_output=True, text=True, encoding="utf-8")
    counts = {what: int(count) for count, what in re.findall(r"(\d+) (passed|failed|error)", done.stdout)}
    failed = counts.get("failed", 0) + counts.get("error", 0)
    return {"passed": counts.get("passed", 0), "failed": max(failed, int(done.returncode != 0))}


def percent(value: float) -> str:
    return f"{100 * value:+.1f}%".replace("-0.0%", "0.0%").replace("+0.0%", "0.0%")


def ratio(numbers: list[float]) -> str:
    return "{:+.2f} ({:+.2f} to {:+.2f})".format(*numbers)


def in_words(found: dict) -> str:
    """The result of the small book in a few sentences, whatever it is."""
    small, drawn = found["ou"]["small"]["base"], found["random"]["small"]
    before, costs, after = small["earned"], sum(small["costs"].values()), small["net"]
    _, low, high = small["sharpe"]
    verdict = ("After costs, OU earned money" if low > 0 else "After costs, OU lost money" if high < 0 else
               "After costs, the result of OU cannot be told from chance")
    better = sum(book < before for book in drawn["earned"])
    return (f"**{verdict}.** In the small book, it {'earned' if before > 0 else 'lost'} {abs(before):.1%} a year "
            f"before\ncosts. The costs were {costs:.1%}, so {abs(after):.1%} a year were "
            f"{'left' if after > 0 else 'lost'}. Before costs, it did better than\n{better} of {len(drawn['earned'])} "
            f"random portfolios.")


def report(name: str, found: dict) -> str:
    ou, held, drawn, tests = found["ou"], found["held"], found["random"], engine(found, SETTINGS.gates)
    columns = [(book, scenario) for book in BOTH for scenario in ("base", "late")]
    kinds = [*ou["small"]["base"]["costs"]]
    main = [["Earned before costs", *(percent(ou[b][s]["earned"]) for b, s in columns)],
            *([kind.capitalize(), *(percent(-ou[b][s]["costs"][kind]) for b, s in columns)] for kind in kinds),
            ["**Left after costs**", *(f"**{percent(ou[b][s]['net'])}**" for b, s in columns)],
            ["Sharpe ratio before costs", *(ratio(ou[b][s]["sharpe_before"]) for b, s in columns)],
            ["**Sharpe ratio after costs**", *(ratio(ou[b][s]["sharpe"]) for b, s in columns)]]
    main = [[row[0].replace("Impact", "Market impact"), *row[1:]] for row in main]
    years = [[f"{BOTH[b]}, {when} costs", *(percent(year[what]) for year in ou[b]["base"]["years"].values())]
             for b in BOTH for when, what in (("before", "earned"), ("after", "net"))]
    levels = [[f"`{scenario}`", *(f"{percent(ou[b][scenario]['net'])}, Sharpe ratio {ou[b][scenario]['sharpe'][0]:+.2f}"
                                  for b in BOTH)] for scenario in LEVELS]
    rows = {"Invested, on a middle day": "{invested:.0%}", "Stocks, on a middle day": "{stocks:.0f}",
            "Days without an opening price for some trade": "{off_balance}",
            "Then long or short by at most": "{largest_net:.1%}",
            "Largest net exposure to a sector, on a middle day": "{sector:.0%}",
            "The same, at most": "{largest_sector:.0%} ({largest_sector_name})",
            "Correlation of its daily results with SPY": "{with_spy:+.2f}"}
    inside = [["Traded in a day", *(f"{ou[b]['base']['traded_a_day']:.0%}" for b in BOTH)],
              *([what, *(form.format(**held[b]) for b in BOTH)] for what, form in rows.items())]
    free, base = (found["money"]["small"][scenario] for scenario in ("free", "base"))
    low, high = np.floor(min(free + base + [100])), np.ceil(max(free + base + [100]))
    luck, mine = sorted(100 * value for value in drawn["small"]["earned"]), 100 * ou["small"]["base"]["earned"]
    bottom, top = np.floor(min(*luck, mine)), np.ceil(max(*luck, mine))
    average, error = np.mean(drawn["small"]["earned"]), np.std(drawn["small"]["earned"], ddof=1) / np.sqrt(len(luck))
    prices = ", ".join(f"{have:.2%} in {year}" for year, have in found["coverage"].items())
    return f"""# What does OU earn?

{in_words(found)}

Measured in {FIRST.year} and {LAST.year}, the [validation years](../docs/specification.md#periods), on `{name}`, by
[definitions](../docs/specification.md#how-a-result-is-measured) that were fixed before. No later price was used. The
verdict on OU follows in Phase 7, on later years. Share of index member-days with a price: {prices}.

## Before and after costs

In an average year, as a share of the money in the book. In brackets is the 95% interval. *A day later* means that
every trade is filled one more day after its signal.

{markdown_table(["", *(f"{BOTH[b]}{', a day later' if s == 'late' else ''}" for b, s in columns)], main)}

{markdown_table(["", *ou["small"]["base"]["years"]], years)}

What became of $100 in the small book, by month. The upper line is before costs, and the lower one after them:

```mermaid
xychart-beta
    title "The small book of OU, in dollars"
    x-axis "Months of {FIRST.year} and {LAST.year}" 1 --> {len(base)}
    y-axis {low:.0f} --> {high:.0f}
    line [{", ".join(map(str, free))}]
    line [{", ".join(map(str, base))}]
```

With other [costs](../docs/specification.md#costs), this is left after them:

{markdown_table(["", *BOTH.values()], levels)}

## Beside random portfolios

{len(luck)} portfolios got random signals instead of those of OU. They hold as many positions, for as long, and are
hedged and traded in the same way. Before costs, their small books make {percent(average)} a year on average, with a
standard error of {error:.1%}. The rising line shows them from the worst to the best, and the flat one is OU:

```mermaid
xychart-beta
    title "Small books before costs, % a year"
    x-axis "Random portfolios" 1 --> {len(luck)}
    y-axis {bottom:.0f} --> {top:.0f}
    line [{", ".join(f"{value:.1f}" for value in luck)}]
    line [{", ".join([f"{mine:.1f}"] * len(luck))}]
```

Gate 5 asks for two things:

{markdown_table(["", "Result", "Passed?"], [[c.mark, c.result, "Yes" if c.passed else "**No**"] for c in tests])}

## What was held

{markdown_table(["", *BOTH.values()], inside)}

The hedge is made for how the stocks moved in the year before. What has changed since then is left, so the results still
move a little with the market.

## What this rests on

- **Every stock can be sold short.** Nobody publishes for free which ones could not be borrowed. So this is assumed.
- **The costs are assumptions,** not quotes from a broker. Cash earns no interest.
- **The number of shares** follows from the opening price itself, which a real order would not know yet."""


def main():
    market = load(sys.argv[1], POINT_IN_TIME)
    data = market.data.prices, market.data.actions
    if "--log" not in sys.argv:
        print(report(sys.argv[1], measure(*data) | {"tests": engine_tests()}))
        return
    with new_run("check", model="ou-baseline", data=market, first=FIRST.date(), last=LAST.date(), seed=TESTS.seeds[0],
                 note="OU in both books on the validation years, beside random portfolios") as run:
        found = measure(*data) | {"tests": engine_tests()}
        run.metrics(**found)
        print(run.write_report("ou_baseline.md", report(sys.argv[1], found)))


if __name__ == "__main__":
    main()
