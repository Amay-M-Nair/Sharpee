"""Same as `sharpee walk-forward`; kept so commands written as scripts/walk_forward.py keep working.

Run `sharpee walk-forward --help` for the options. The code is in src/sharpee/commands/.
"""

import sys

from sharpee.cli import main

if __name__ == "__main__":
    main(["walk-forward", *sys.argv[1:]])
