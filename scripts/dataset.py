"""Can the dataset be trusted and rebuilt? (Gate 2)

    python scripts/dataset.py ID [--log]          # about two minutes

Builds it again from its two downloads, and counts what the checks doubt and what nobody has explained.
"""

import sys

from sharpee.config import DATA, load_settings
from sharpee.ingestion.snapshots import read_manifest
from sharpee.preprocessing.dataset import build
from sharpee.preprocessing.universe import choose, coverage, load
from sharpee.registry import INDEX_MEMBERS, POINT_IN_TIME, new_run
from sharpee.validation.validate import explain

SETTINGS = load_settings()


def measure(name: str) -> dict:
    data, known = build(*read_manifest(name, DATA)["from"])
    doubts = data.doubts[data.doubts["used"]]
    without = doubts[explain(doubts) == ""]
    chosen = choose(data.prices, POINT_IN_TIME, SETTINGS)
    months = chosen[~chosen.index.to_period("M").duplicated()]
    new = (months & ~months.shift(fill_value=False)).sum(axis=1).iloc[1:]
    final = data.actions[data.actions["kind"] == "final"].set_index("security")["source"]
    return {
        "rebuilt": known and data.manifest["id"] == name,
        "companies": data.manifest["companies"], "prices": len(data.prices), "actions": len(data.actions),
        "left": len(final), "left_unknown": int((final == "assumed").sum()),
        "doubts": doubts["check"].value_counts().to_dict(), "other_doubts": len(data.doubts) - len(doubts),
        "unexplained": [f"{row.security} {row.date:%Y-%m-%d} {row.check}" for row in without.itertuples()],
        "coverage": {str(year): round(share, 5) for year, share in coverage(data.prices, SETTINGS).items()},
        "chosen": {"per_month": sorted(set(months.sum(axis=1))), "months": len(months),
                   "companies": int(months.any().sum()), "new": round(new.mean(), 1),
                   "left_since": int((months.any() & months.columns.isin(final.index)).sum())}}


def table(head: list[str], rows: list[list]) -> str:
    return "\n".join(f"| {' | '.join(map(str, line))} |" for line in [head, ["---"] * len(head), *rows])


def report(name: str, found: dict) -> str:
    chosen = found["chosen"]
    size = " or ".join(map(str, chosen["per_month"]))
    facts = table(["", ""], [
        ["Companies", f"{found['companies']:,}"],
        ["Daily prices", f"{found['prices']:,}"],
        ["Dividends, splits and other events", f"{found['actions']:,}"],
        ["Companies that left the market, with what their shares brought",
         f"{found['left']}, {found['left_unknown'] or 'none'} of them unknown"],
        ["Built again from the same downloads", "The same checksums" if found["rebuilt"] else "**Different**"]])
    years = table(["Year", "Share of member-days with a price"],
                  [[year, f"{share:.2%}"] for year, share in found["coverage"].items()])
    doubts = table(["Check", "Doubts"], [[check.capitalize(), count] for check, count in found["doubts"].items()])
    but = f", except {', '.join(found['unexplained'])}," if found["unexplained"] else ""
    return f"""# The dataset

`{name}` holds every company that was in the index since October 2013, and SPY. All later steps start from it.
It was built from two downloads by the [rules](../docs/data_checks.md), and its
[manifest](../data/manifests/{name}.json) names them.

{facts}

## Which days have a price

{years}

## The stocks of each month

Each of the {chosen["months"]} months has {size} stocks. On average, {chosen["new"]} of them are new.
{chosen["companies"]} companies were chosen at some time, and {chosen["left_since"]} of them have left the market since.

## What the checks doubt

These doubts are on days that a later step reads. All of them{but} are explained in
[`explained_doubts.csv`](../configs/explained_doubts.csv).

{doubts}

Another {found["other_doubts"]} are on days that nothing reads."""


def main():
    name, days = sys.argv[1], SETTINGS.data
    found = measure(name)
    if "--log" not in sys.argv:
        print(report(name, found))
        return
    with new_run("check", model="dataset", data=load(name, INDEX_MEMBERS), first=days.first_price_date,
                 last=days.last_date) as run:
        run.metrics(**found)
        print(run.write_report("dataset.md", report(name, found)))


if __name__ == "__main__":
    main()
