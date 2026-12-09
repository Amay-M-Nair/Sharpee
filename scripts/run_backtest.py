"""Same as `sharpee backtest`; kept so commands written as scripts/run_backtest.py keep working.

Run `sharpee backtest --help` for the options. The code is in src/sharpee/commands/.
"""

import sys

from sharpee.cli import main

if __name__ == "__main__":
    main(["backtest", *sys.argv[1:]])
