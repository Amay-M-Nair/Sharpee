"""The `sharpee` command.

    sharpee settings     # check every settings file, then print the values that would run
"""

import argparse
import sys
from dataclasses import fields, is_dataclass

from .config import LAST_OPEN_DATE, ConfigError, load_settings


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


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="sharpee", description="Statistical arbitrage research on US stocks.")
    commands = parser.add_subparsers(dest="command", required=True, metavar="COMMAND")
    commands.add_parser("settings", help="check and print the settings").set_defaults(run=settings)
    args = parser.parse_args(argv)
    try:
        args.run(args)
    except ConfigError as error:
        print(f"sharpee: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
