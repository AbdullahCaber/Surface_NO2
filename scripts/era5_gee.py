"""ERA5 at the EEA stations via Earth Engine (alternative to the queued CDS download).

Needs data/interim/eea_station_day.parquet first (python scripts/eea.py process).

    python scripts/era5_gee.py download   # month by month into data/raw/era5_gee/ (resumable)
    python scripts/era5_gee.py process    # -> data/interim/era5_station_day.parquet
"""

import argparse
import logging

import pandas as pd

from no2.config import ROOT, load_sources
from no2.sources import era5_gee


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("step", choices=["download", "process"])
    parser.add_argument("--countries", nargs="*", help="limit to these countries (e.g. DE NL)")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    cfg = load_sources()
    raw_dir = ROOT / cfg["paths"]["raw"] / "era5_gee"
    eea = pd.read_parquet(ROOT / cfg["paths"]["interim"] / "eea_station_day.parquet")
    stations = eea[["station_id", "country", "lat", "lon"]].drop_duplicates("station_id")
    if args.countries:
        stations = stations[stations["country"].isin(args.countries)]

    if args.step == "download":
        era5_gee.download_months(cfg, stations, raw_dir)
        return

    met = era5_gee.load(raw_dir)
    target = ROOT / cfg["paths"]["interim"] / "era5_station_day.parquet"
    met.to_parquet(target, index=False)
    logging.info("wrote %s: %d rows, %d stations, %s..%s", target, len(met),
                 met["station_id"].nunique(), met["date"].min().date(), met["date"].max().date())


if __name__ == "__main__":
    main()
