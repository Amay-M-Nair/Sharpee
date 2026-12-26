"""The `sharpee` command.

    sharpee settings     # check every settings file, then print the values that would run
    sharpee runs         # list every logged run, and check that no record was changed or removed
"""

import argparse
import sys
from dataclasses import fields, is_dataclass

from .config import LAST_OPEN_DATE, ConfigError, load_settings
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
        shown = [f"{k} {v:.4g}" if isinstance(v, float) else f"{k} {v}" for k, v in r.metrics.items()][:4]
        what = ", ".join(shown) or (r.result or {}).get("error") or ""
        stocks = r.start.get("universe") or r.start["dataset"]           # run 0001 is older than the universe field
        print(f"{r.number:04d}  {r.start['started'][:10]}  {r.start['purpose']:6}  {r.start['model']:16}  {stocks:13}  "
              f"{r.status:10}  {what}")
    print(f"{len(logged)} runs, {attempts()} settings tried while tuning. No record was changed or removed.")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="sharpee", description="Statistical arbitrage research on US stocks.")
    commands = parser.add_subparsers(dest="command", required=True, metavar="COMMAND")
    commands.add_parser("settings", help="check and print the settings").set_defaults(run=settings)
    commands.add_parser("runs", help="list every run and check the log").set_defaults(run=runs)
    args = parser.parse_args(argv)
    try:
        args.run(args)
    except (ConfigError, RegistryError) as error:
        print(f"sharpee: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
