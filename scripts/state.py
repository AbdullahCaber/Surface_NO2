"""Pack and unpack the data a weekly update needs, so GitHub Actions can run update.py.

The runner starts empty. The "state" is everything update.py reads besides the files it
downloads again anyway (the unverified EEA files):

    data/interim/*.parquet          EEA, S5P, ERA5 and static tables
    data/raw/eea/metadata.csv       station metadata
    data/raw/s5p/*.parquet          monthly satellite files (finished months are not refetched)
    data/raw/era5_gee/*.parquet     monthly meteorology files

Commands:
    python scripts/state.py pack data-state.tar        # state -> one archive
    python scripts/state.py unpack data-state.tar      # archive -> data/
    python scripts/state.py table station_day.zip      # processed table for collaborators
    python scripts/state.py notes release_notes.md     # last days + build report

First time, on the computer that has the data: pack, make a release with the tag
data-latest and upload data-state.tar and station_day.zip to it (README, "Weekly update").
"""

from __future__ import annotations

import argparse
import datetime as dt
import tarfile
import zipfile
from pathlib import Path

import pandas as pd

from no2.config import ROOT

STATE = ["data/interim/*.parquet", "data/raw/eea/metadata.csv", "data/raw/s5p/*.parquet",
         "data/raw/era5_gee/*.parquet"]
GITHUB_ASSET_LIMIT = 2 * 1024**3


def state_files(root: Path = ROOT) -> list[Path]:
    files: list[Path] = []
    for pattern in STATE:
        files += sorted(root.glob(pattern))
    return files


def pack(archive: Path, root: Path = ROOT) -> int:
    files = state_files(root)
    if not any(f.name == "eea_station_day.parquet" for f in files):
        raise SystemExit("data/interim/eea_station_day.parquet not found: nothing to pack")
    with tarfile.open(archive, "w") as tar:
        for f in files:
            tar.add(f, arcname=f.relative_to(root).as_posix())
    size = archive.stat().st_size
    print(f"{archive}: {len(files)} files, {size / 1024**2:.0f} MB")
    if size > GITHUB_ASSET_LIMIT:
        print("warning: larger than the 2 GB limit of a GitHub release asset")
    return size


def unpack(archive: Path, root: Path = ROOT) -> int:
    with tarfile.open(archive) as tar:
        members = tar.getmembers()
        for m in members:  # only plain files inside data/
            target = (root / m.name).resolve()
            if not (m.isfile() and m.name.startswith("data/")
                    and str(target).startswith(str((root / "data").resolve()))):
                raise SystemExit(f"unexpected entry in {archive}: {m.name}")
        try:
            tar.extractall(root, members=members, filter="data")
        except TypeError:  # Python without extraction filters
            tar.extractall(root, members=members)
    print(f"unpacked {len(members)} files from {archive}")
    return len(members)


def table(archive: Path, root: Path = ROOT) -> int:
    folder = root / "data" / "processed" / "station_day"
    files = sorted(folder.rglob("*.parquet"))
    if not files:
        raise SystemExit(f"no parquet files under {folder}")
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_STORED) as z:
        for f in files:
            z.write(f, f.relative_to(folder.parent).as_posix())
        report = root / "data" / "processed" / "report.txt"
        if report.exists():
            z.write(report, "report.txt")
    print(f"{archive}: {len(files)} parquet files, {archive.stat().st_size / 1024**2:.0f} MB")
    return len(files)


def notes(path: Path, root: Path = ROOT) -> None:
    interim = root / "data" / "interim"
    lines = [f"Updated {dt.datetime.now(dt.UTC):%Y-%m-%d %H:%M} UTC by the weekly workflow.",
             "", "Last day per source:"]
    for name in ["eea", "s5p", "era5"]:
        f = interim / f"{name}_station_day.parquet"
        if f.exists():
            last = pd.read_parquet(f, columns=["date"])["date"].max()
            lines.append(f"- {name}: {pd.Timestamp(last).date()}")
    report = root / "data" / "processed" / "report.txt"
    if report.exists():
        lines += ["", "```", report.read_text(encoding="utf-8").rstrip(), "```"]
    lines += ["", "Assets: station_day.zip (the table, unzip into data/processed/), "
              "data-state.tar (input of the next weekly run)."]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(path.read_text(encoding="utf-8"))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["pack", "unpack", "table", "notes"])
    parser.add_argument("path", type=Path)
    args = parser.parse_args()
    {"pack": pack, "unpack": unpack, "table": table, "notes": notes}[args.command](args.path)


if __name__ == "__main__":
    main()
