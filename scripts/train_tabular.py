"""Same as `sharpee tabular`; kept so commands written as scripts/train_tabular.py keep working.

Run `sharpee tabular --help` for the options. The code is in src/sharpee/commands/.
"""

import sys

from sharpee.cli import main

if __name__ == "__main__":
    main(["tabular", *sys.argv[1:]])
