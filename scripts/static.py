"""Static context around the EEA stations (WorldCover, Sentinel-2 NDVI, DEM) via Earth Engine.

Needs data/interim/eea_station_day.parquet first (python scripts/eea.py process).

    python scripts/static.py           # -> data/interim/static.parquet (one row per station)
    python scripts/static.py --local   # adds built/tree share within 100 m and 300 m to it
                                       # (experiment F), then run scripts/build.py again
"""

import argparse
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

    parser = argparse.ArgumentParser()
    parser.add_argument("--local", action="store_true")
    args = parser.parse_args()
    target = interim / "static.parquet"
    if args.local:
        base = pd.read_parquet(target)
        base = base.drop(columns=[c for c in static_gee.LOCAL_COLUMNS if c in base.columns])
        local = static_gee.download_local(stations)
        static = validate(base.merge(local, on="station_id", how="left", validate="1:1"),
                          partial=True)
        static.to_parquet(target, index=False)
        logging.info("wrote %s: %d stations with local columns", target, len(static))
        print(static[static_gee.LOCAL_COLUMNS].describe().round(3).to_string())
        return
    static = validate(static_gee.download(stations), partial=True)
    static.to_parquet(target, index=False)
    logging.info("wrote %s: %d stations", target, len(static))
    print(static[static_gee.COLUMNS].describe().round(3).to_string())
    missing = static[static_gee.COLUMNS].isna().sum()
    if missing.any():
        print("stations without a value:\n" + missing[missing > 0].to_string())


if __name__ == "__main__":
    main()
