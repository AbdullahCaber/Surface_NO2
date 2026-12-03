"""Sentinel-5P NO2 at the EEA stations, via Earth Engine.

Needs data/interim/eea_station_day.parquet first (python scripts/eea.py process).

    python scripts/s5p.py download   # month by month into data/raw/s5p/ (resumable)
    python scripts/s5p.py process    # -> data/interim/s5p_station_day.parquet + cloud report
"""

import argparse
import logging

import pandas as pd

from no2.config import ROOT, load_sources
from no2.sources import s5p_gee


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("step", choices=["download", "process"])
    parser.add_argument("--countries", nargs="*", help="limit to these countries (e.g. DE NL)")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    cfg = load_sources()
    raw_dir = ROOT / cfg["paths"]["raw"] / "s5p"
    eea = pd.read_parquet(ROOT / cfg["paths"]["interim"] / "eea_station_day.parquet")
    stations = eea[["station_id", "country", "lat", "lon"]].drop_duplicates("station_id")
    if args.countries:
        stations = stations[stations["country"].isin(args.countries)]

    if args.step == "download":
        s5p_gee.download_months(cfg, stations, raw_dir)
        return

    s5p = s5p_gee.load(raw_dir)
    target = ROOT / cfg["paths"]["interim"] / "s5p_station_day.parquet"
    s5p.to_parquet(target, index=False)
    logging.info("wrote %s: %d rows", target, len(s5p))

    s5p = s5p.merge(stations[["station_id", "country"]], on="station_id")
    s5p["month"] = s5p["date"].dt.month
    report = s5p.pivot_table(
        index="country", columns="month", values="s5p_no2",
        aggfunc=lambda s: round(s.isna().mean(), 2),
    )
    print("Share of station-days without a satellite value (clouds), by country and month:")
    print(report.to_string())


if __name__ == "__main__":
    main()
