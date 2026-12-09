"""Same as `sharpee download`; kept so commands written as scripts/download_data.py keep working.

Run `sharpee download --help` for the options. The code is in src/sharpee/commands/.
"""

import sys

from sharpee.cli import main

if __name__ == "__main__":
    main(["download", *sys.argv[1:]])
