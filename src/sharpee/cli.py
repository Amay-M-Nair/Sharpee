"""The `sharpee` command.

    sharpee settings     # check every settings file, then print the values that would run
    sharpee runs         # list every logged run, and check that no record was changed or removed
    sharpee sources      # ask every data source for a few known days, which also tests the keys in .env
    sharpee gate 1       # is this gate passed? With --write, the answer goes into docs/gates.md
"""

import argparse
import sys
from dataclasses import fields, is_dataclass
from datetime import date

from . import gates
from .config import LAST_OPEN_DATE, ConfigError, load_settings
from .ingestion import SOURCES, NoData, ProviderError, open_provider
from .registry import RegistryError, all_runs, attempts, problems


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
    command = commands.add_parser("gate", help="answer a gate from the newest run that measured it")
    command.add_argument("number", type=int)
    command.add_argument("--write", action="store_true", help="put the answer into docs/gates.md")
    command.set_defaults(run=gate)
    args = parser.parse_args(argv)
    try:
        args.run(args)
    except (ConfigError, RegistryError, ProviderError, gates.GateError) as error:
        print(f"sharpee: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
