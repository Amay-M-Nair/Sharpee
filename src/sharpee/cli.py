"""The `sharpee` command."""

import argparse
import sys
from dataclasses import fields, is_dataclass
from datetime import date

from . import gates
from .config import LAST_OPEN_DATE, ConfigError, load_settings
from .ingestion import SOURCES, NoData, ProviderError, open_provider, pipeline
from .ingestion.securities import known
from .ingestion.snapshots import SnapshotError, open_snapshot
from .preprocessing import dataset
from .registry import RegistryError, all_runs, attempts, problems
from .validation.validate import explain, validate


def show(value, indent: int = 0):
    pad = "  " * indent
    items = value.items() if isinstance(value, dict) else ((f.name, getattr(value, f.name)) for f in fields(value))
    for name, item in items:
        if is_dataclass(item) or isinstance(item, dict):
            print(f"{pad}{name}")
            show(item, indent + 1)
        elif isinstance(item, tuple) and is_dataclass(item[0]):
            print(f"{pad}{name}")
            for i, part in enumerate(item, 1):
                print(f"{pad}  {i}: " + ", ".join(f"{f.name} {getattr(part, f.name)}" for f in fields(part)))
        else:
            print(f"{pad}{name}: {item}")


def settings(_):
    show(load_settings())
    print(f"\nAll settings are valid. Prices after {LAST_OPEN_DATE} are closed.")


def runs(_):
    if damage := problems():
        raise RegistryError("the log is damaged:\n" + "\n".join(f"  - {d}" for d in damage))
    logged = all_runs()
    for r in logged:
        shown = [f"{k} {v:.4g}" if isinstance(v, float) else f"{k} {v}" for k, v in r.metrics.items()
                 if not isinstance(v, dict | list)][:4]
        what = ", ".join(shown) or (r.result or {}).get("error") or ""
        stocks = r.start.get("universe") or r.start["dataset"]           # run 0001 is older than the universe field
        print(f"{r.number:04d}  {r.start['started'][:10]}  {r.start['purpose']:6}  {r.start['model']:16}  {stocks:13}  "
              f"{r.status:10}  {what}")
    print(f"{len(logged)} runs, {attempts()} settings tried while tuning. No record was changed or removed.")


def sources(_):
    first, last, expected = date(2025, 12, 22), date(2025, 12, 31), 7          # without Christmas Day
    broken = []
    for name in SOURCES:
        try:
            days = len(open_provider(name).fetch("AAPL", first, last).prices)
            answer = "works" if days == expected else f"returned {days} days instead of {expected}"
        except (ProviderError, NoData) as error:
            answer = str(error)
        if answer != "works":
            broken.append(name)
        print(f"{name:10}  {answer}")
    if broken:
        raise ProviderError(f"not usable yet: {', '.join(broken)}")


def company(text: str) -> str:
    if text not in known():
        raise argparse.ArgumentTypeError(f"no company has the ID {text}, see configs/index_members.csv")
    return text


def download(args):
    days = load_settings().data
    saved = pipeline.download(args.source, args.companies or known(), days.first_price_date, days.last_date)
    found = saved.manifest
    print(f"saved as {found['id']}: {len(found['companies'])} companies, {len(saved.prices):,} daily prices, "
          f"{len(saved.actions):,} corporate actions")
    if found["no_data"]:
        print(f"{args.source} has nothing on {', '.join(found['no_data'])}")
    if found["quarantined"]:
        raise ProviderError(f"kept out: {', '.join(found['quarantined'])}. "
                            f"The reasons are in data/quarantine/{found['id']}/report.txt")


def check(args):
    companies, doubts = validate(open_snapshot(args.alpaca), open_snapshot(args.yfinance), load_settings().validation)
    used, prices = doubts[doubts["used"]], sum(len(company.prices) for company in companies.values())
    shown = used[explain(used) == ""]
    for row in shown.itertuples():
        print(f"{row.security:12}  {row.date:%Y-%m-%d}  {row.check:14}  {row.reason}")
    print(f"{len(companies)} companies, {prices:,} daily prices")
    print(f"{len(shown)} new doubts on days that are used, {len(used) - len(shown)} explained ones, and "
          f"{len(doubts) - len(used)} on other days")


def build(args):
    data, known = dataset.build(args.alpaca, args.yfinance)
    about = data.manifest
    print(f"{'the same as before' if known else 'built'}: {about['id']}, {about['companies']} companies, "
          f"{len(data.prices):,} daily prices, {len(data.actions):,} corporate actions")
    print(f"{about['doubts']} doubts on days that are used, see sharpee check")


def gate(args):
    passed, text = gates.answer(args.number)
    print(text)
    if args.write:
        gates.write(args.number, text)
        print(f"written to {gates.ANSWERS.name}")
    if not passed:
        raise gates.GateError(f"gate {args.number} is not passed")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="sharpee", description="Statistical arbitrage research on US stocks.")
    commands = parser.add_subparsers(dest="command", required=True, metavar="COMMAND")
    commands.add_parser("settings", help="check and print the settings").set_defaults(run=settings)
    commands.add_parser("runs", help="list every run and check the log").set_defaults(run=runs)
    commands.add_parser("sources", help="test the connection to every data source").set_defaults(run=sources)
    command = commands.add_parser("download", help="save the prices and corporate actions of some companies")
    command.add_argument("source", choices=SOURCES)
    command.add_argument("companies", nargs="*", type=company, metavar="ID",
                         help="for example META or TWTR-2022, or none for every company of the index and SPY")
    command.set_defaults(run=download)
    for name, run, text in (("check", check, "look for wrong data in two downloads of the same companies"),
                            ("build", build, "make the data for the later steps from two downloads")):
        command = commands.add_parser(name, help=text)
        command.add_argument("alpaca", metavar="ALPACA_ID")
        command.add_argument("yfinance", metavar="YFINANCE_ID")
        command.set_defaults(run=run)
    command = commands.add_parser("gate", help="answer a gate from the newest run that measured it")
    command.add_argument("number", type=int)
    command.add_argument("--write", action="store_true", help="put the answer into docs/gates.md")
    command.set_defaults(run=gate)
    args = parser.parse_args(argv)
    try:
        args.run(args)
    except (ConfigError, RegistryError, ProviderError, SnapshotError, gates.GateError) as error:
        print(f"sharpee: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
