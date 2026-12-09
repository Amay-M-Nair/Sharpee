"""Same as `sharpee export-dashboard`; kept so commands written as scripts/export_dashboard.py keep working.

Run `sharpee export-dashboard --help` for the options. The code is in src/sharpee/commands/.
"""

import sys

from sharpee.cli import main

if __name__ == "__main__":
    main(["export-dashboard", *sys.argv[1:]])
