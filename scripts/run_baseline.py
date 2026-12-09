"""Same as `sharpee baseline`; kept so commands written as scripts/run_baseline.py keep working.

Run `sharpee baseline --help` for the options. The code is in src/sharpee/commands/.
"""

import sys

from sharpee.cli import main

if __name__ == "__main__":
    main(["baseline", *sys.argv[1:]])
