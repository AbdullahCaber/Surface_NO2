"""Preliminary station_day from the EEA and S5P interim files (no ERA5, no static columns).

    python scripts/make_interim_table.py                     # data/interim/*.parquet
    python scripts/make_interim_table.py --eea <file> --s5p <file> --out <dir>

Writes data/scratch/station_day_s5p/year=YYYY/country=XX/ and a coverage report next to it.
Never writes to data/processed/. Logic and tests: src/no2/interim.py, tests/test_interim.py.
"""

import sys

from no2.interim import main

if __name__ == "__main__":
    sys.exit(main())
