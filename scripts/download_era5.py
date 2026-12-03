"""Download ERA5 for the configured period, month by month. Safe to stop and restart.

    python scripts/download_era5.py
"""

import logging
from pathlib import Path

from no2.config import ROOT, load_sources
from no2.sources.era5 import download_months


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    cfg = load_sources()
    raw_dir = ROOT / Path(cfg["paths"]["raw"]) / "era5"
    paths = download_months(cfg, raw_dir)
    logging.info("done: %d monthly files in %s", len(paths), raw_dir)


if __name__ == "__main__":
    main()
