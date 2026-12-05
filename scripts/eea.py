"""EEA ground station data.

    python scripts/eea.py download   # hourly NO2 + metadata into data/raw/eea/ (skips existing)
    python scripts/eea.py metadata   # only the station metadata CSV (retries if the server is busy)
    python scripts/eea.py process    # -> data/interim/eea_station_day.parquet
"""

import argparse
import logging

from no2.config import ROOT, load_sources
from no2.sources import eea


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("step", choices=["download", "metadata", "process"])
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    cfg = load_sources()
    raw_dir = ROOT / cfg["paths"]["raw"] / "eea"

    if args.step == "download":
        eea.download(cfg, raw_dir)
        return
    if args.step == "metadata":
        eea.download_metadata(raw_dir)
        return

    out = eea.process(cfg, raw_dir)
    target = ROOT / cfg["paths"]["interim"] / "eea_station_day.parquet"
    target.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(target, index=False)

    logging.info("wrote %s: %d rows, %d stations", target, len(out), out["station_id"].nunique())
    summary = out.groupby("country").agg(
        stations=("station_id", "nunique"),
        days=("date", "nunique"),
        daily_missing=("no2_daily", lambda s: round(s.isna().mean(), 3)),
        overpass_missing=("no2_overpass", lambda s: round(s.isna().mean(), 3)),
        verified_share=("verified", "mean"),
    )
    print(summary.to_string())


if __name__ == "__main__":
    main()
