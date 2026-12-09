"""Same as `sharpee power`; kept so commands written as scripts/power_analysis.py keep working.

Run `sharpee power --help` for the options. The code is in src/sharpee/commands/.
"""

import sys

from sharpee.cli import main

if __name__ == "__main__":
    main(["power", *sys.argv[1:]])
