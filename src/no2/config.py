"""Load configs/sources.yaml and resolve the date range."""

from __future__ import annotations

import datetime as dt
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]


def load_sources(path: str | Path = ROOT / "configs" / "sources.yaml") -> dict:
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    period = cfg["period"]
    start = dt.date.fromisoformat(period["start"])
    if period.get("end"):
        end = dt.date.fromisoformat(period["end"])
    else:
        end = dt.date.today() - dt.timedelta(days=period.get("lag_days", 7))
    cfg["period"]["start_date"] = start
    cfg["period"]["end_date"] = end
    return cfg


def months_between(start: dt.date, end: dt.date) -> list[tuple[int, int]]:
    """All (year, month) pairs from start's month to end's month, inclusive."""
    out = []
    y, m = start.year, start.month
    while (y, m) <= (end.year, end.month):
        out.append((y, m))
        y, m = (y + 1, 1) if m == 12 else (y, m + 1)
    return out
