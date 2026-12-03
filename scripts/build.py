"""Build the station_day table from the downloaded sources.

Needs:  data/interim/eea_station_day.parquet   (python scripts/eea.py process)
        data/interim/s5p_station_day.parquet   (python scripts/s5p.py process)
        data/raw/era5/era5_*.nc                (python scripts/download_era5.py)
Optional: data/interim/static.parquet          (static_gee, later)

    python scripts/build.py   # -> data/processed/station_day/ + data/processed/report.txt
"""

import logging

import pandas as pd

from no2.build import build_station_day, report, write_station_day
from no2.config import ROOT, load_sources
from no2.sources import era5


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    cfg = load_sources()
    interim = ROOT / cfg["paths"]["interim"]
    processed = ROOT / cfg["paths"]["processed"]

    eea = pd.read_parquet(interim / "eea_station_day.parquet")
    s5p = pd.read_parquet(interim / "s5p_station_day.parquet")

    era5_files = sorted((ROOT / cfg["paths"]["raw"] / "era5").glob("era5_*.nc"))
    if not era5_files:
        raise FileNotFoundError("no ERA5 files yet: run python scripts/download_era5.py")
    stations = eea[["station_id", "lat", "lon"]].drop_duplicates("station_id")
    logging.info("sampling ERA5 (%d monthly files) at %d stations", len(era5_files), len(stations))
    met = era5.sample_at_stations(era5_files, stations)

    static_path = interim / "static.parquet"
    static = pd.read_parquet(static_path) if static_path.exists() else None
    if static is None:
        logging.info("no static.parquet yet: building without static columns")

    df = build_station_day(eea, s5p, met, static)
    write_station_day(df, processed / "station_day")

    text = report(df)
    (processed / "report.txt").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
