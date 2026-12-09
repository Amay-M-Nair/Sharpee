"""Same as `sharpee train`; kept so commands written as scripts/train_model.py keep working.

Run `sharpee train --help` for the options. The code is in src/sharpee/commands/.
"""

import sys

from sharpee.cli import main

if __name__ == "__main__":
    main(["train", *sys.argv[1:]])
