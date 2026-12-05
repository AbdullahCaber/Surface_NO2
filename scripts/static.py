"""Static context around the EEA stations (WorldCover, Sentinel-2 NDVI, DEM) via Earth Engine.

Needs data/interim/eea_station_day.parquet first (python scripts/eea.py process).

    python scripts/static.py   # -> data/interim/static.parquet (one row per station)
"""

import logging

import pandas as pd

from no2.config import ROOT, load_sources
from no2.schema import validate
from no2.sources import static_gee


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    cfg = load_sources()
    interim = ROOT / cfg["paths"]["interim"]
    eea = pd.read_parquet(interim / "eea_station_day.parquet")
    stations = eea[["station_id", "lat", "lon"]].drop_duplicates("station_id")

    static = validate(static_gee.download(stations), partial=True)
    target = interim / "static.parquet"
    static.to_parquet(target, index=False)
    logging.info("wrote %s: %d stations", target, len(static))
    print(static[static_gee.COLUMNS].describe().round(3).to_string())
    missing = static[static_gee.COLUMNS].isna().sum()
    if missing.any():
        print("stations without a value:\n" + missing[missing > 0].to_string())


if __name__ == "__main__":
    main()
