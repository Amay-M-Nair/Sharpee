"""Same as `sharpee sanity`; kept so commands written as scripts/sanity_synthetic.py keep working.

Run `sharpee sanity --help` for the options. The code is in src/sharpee/commands/.
"""

import sys

from sharpee.cli import main

if __name__ == "__main__":
    main(["sanity", *sys.argv[1:]])
