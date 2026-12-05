"""Build the station_day table from the downloaded sources.

Needs:  data/interim/eea_station_day.parquet   (python scripts/eea.py process)
        data/interim/s5p_station_day.parquet   (python scripts/s5p.py process)
        data/interim/era5_station_day.parquet  (python scripts/era5_gee.py process)
Optional: data/interim/static.parquet          (python scripts/static.py)

    python scripts/build.py   # -> data/processed/station_day/ + data/processed/report.txt
"""

import logging

import pandas as pd

from no2.build import build_station_day, report, write_station_day
from no2.config import ROOT, load_sources


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    cfg = load_sources()
    interim = ROOT / cfg["paths"]["interim"]
    processed = ROOT / cfg["paths"]["processed"]

    eea = pd.read_parquet(interim / "eea_station_day.parquet")
    s5p = pd.read_parquet(interim / "s5p_station_day.parquet")

    met = pd.read_parquet(interim / "era5_station_day.parquet")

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
