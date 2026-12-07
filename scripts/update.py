"""Incremental update: fetch the days since the last run and rebuild the recent years.

Needs one full run first (eea.py, s5p.py, era5_gee.py, static.py, build.py). After that:

    python scripts/update.py                   # all steps
    python scripts/update.py --dry-run         # only print what would be updated
    python scripts/update.py --refresh-days 60 # look further back (default 30)
    python scripts/update.py --skip static     # leave out steps: eea s5p era5 static build

What it does, in order:
1. EEA: download the unverified (E2a) files again (they grow every day; airbase would skip
   them otherwise), process only the window `since`..end, replace those days in
   data/interim/eea_station_day.parquet. Verified (E1a) files are not downloaded: the EEA
   publishes a new verified year once a year; then run `eea.py download` + `process` fully.
2. S5P and ERA5: fetch again the months that overlap the window (plus months that lack
   stations), then rewrite the interim tables.
3. Static: only stations that are not in static.parquet yet.
4. Build: join everything, rewrite only the year partitions from `since` on, new report.txt.

since = last EEA day already on disk - refresh_days + 1. The window looks back on purpose:
unverified values are revised for some weeks and Earth Engine adds late days.
end = today - lag_days (configs/sources.yaml).

Week 2: run weekly from .github/workflows/update-data.yml.
"""

import argparse
import datetime as dt
import logging
from pathlib import Path

import pandas as pd

from no2.build import build_station_day, report, write_station_day
from no2.config import ROOT, load_sources
from no2.schema import validate
from no2.sources import eea, era5_gee, s5p_gee, static_gee
from no2.update import (
    last_date,
    refresh_start,
    replace_from,
    stations_without_static,
    years_between,
)

STEPS = ["eea", "s5p", "era5", "static", "build"]
log = logging.getLogger("update")


def read_if_exists(path: Path) -> pd.DataFrame | None:
    return pd.read_parquet(path) if path.exists() else None


def write(df: pd.DataFrame, path: Path) -> None:
    """Write next to the target first, then replace it: a crash never leaves half a file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".part")
    df.to_parquet(tmp, index=False)
    tmp.replace(path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--refresh-days", type=int, default=30)
    parser.add_argument("--skip", nargs="*", choices=STEPS, default=[])
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    cfg = load_sources()
    raw = ROOT / cfg["paths"]["raw"]
    interim = ROOT / cfg["paths"]["interim"]
    processed = ROOT / cfg["paths"]["processed"]
    paths = {
        "eea": interim / "eea_station_day.parquet",
        "s5p": interim / "s5p_station_day.parquet",
        "era5": interim / "era5_station_day.parquet",
        "static": interim / "static.parquet",
    }

    eea_old = read_if_exists(paths["eea"])
    if eea_old is None:
        raise SystemExit(f"{paths['eea']} not found: run the full pipeline once first (README)")
    end: dt.date = cfg["period"]["end_date"]
    before = {k: last_date(read_if_exists(p)) for k, p in paths.items() if k != "static"}
    since = refresh_start(before["eea"], cfg["period"]["start_date"], args.refresh_days)

    print(f"last days on disk: {before}")
    print(f"recompute {since} .. {end}  (steps: {[s for s in STEPS if s not in args.skip]})")
    if since > end:
        raise SystemExit("nothing to do: the window is empty")
    if args.dry_run:
        return

    # 1. EEA ---------------------------------------------------------------------------
    eea_all = eea_old
    if "eea" not in args.skip:
        eea.download(cfg, raw / "eea", datasets=["unverified"], overwrite=True)
        new = eea.process(cfg, raw / "eea", start=since, end=end)
        eea_all = validate(replace_from(eea_old, new, since), partial=True)
        write(eea_all, paths["eea"])
        log.info("EEA: %d rows (%+d), last day %s", len(eea_all), len(eea_all) - len(eea_old),
                 last_date(eea_all))
    stations = eea_all[["station_id", "country", "lat", "lon"]].drop_duplicates("station_id")

    # 2. S5P and ERA5 ------------------------------------------------------------------
    if "s5p" not in args.skip:
        s5p_gee.download_months(cfg, stations, raw / "s5p", refresh_from=since)
        write(s5p_gee.load(raw / "s5p"), paths["s5p"])
    if "era5" not in args.skip:
        era5_gee.download_months(cfg, stations, raw / "era5_gee", refresh_from=since)
        write(era5_gee.load(raw / "era5_gee"), paths["era5"])

    # 3. Static: only new stations -----------------------------------------------------
    static = read_if_exists(paths["static"])
    if "static" not in args.skip:
        missing = stations_without_static(stations, static)
        if len(missing):
            log.info("static: %d new stations", len(missing))
            fresh = static_gee.download(missing[["station_id", "lat", "lon"]])
            static = fresh if static is None else pd.concat([static, fresh], ignore_index=True)
            static = validate(static, partial=True)
            write(static, paths["static"])
        else:
            log.info("static: no new stations")

    # 4. Build -------------------------------------------------------------------------
    if "build" not in args.skip:
        df = build_station_day(
            eea_all, pd.read_parquet(paths["s5p"]), pd.read_parquet(paths["era5"]), static
        )
        out_dir = processed / "station_day"
        years = years_between(since, end) if out_dir.exists() else None
        write_station_day(df, out_dir, years=years)
        text = report(df)
        (processed / "report.txt").write_text(text, encoding="utf-8")
        log.info("station_day: %d rows, rewrote years %s", len(df), years or "all")

    after = {k: last_date(read_if_exists(p)) for k, p in paths.items() if k != "static"}
    print(f"last days before: {before}")
    print(f"last days after:  {after}")


if __name__ == "__main__":
    main()
