"""Fetch the days missing since the last update (last date in station_day -> today - lag).

Owner: Abdullah (week 1, 6 Dec). Reuses the download functions of each source with a
shorter date range, rebuilds the affected partitions and validates them with the schema.
Week 2: run weekly from .github/workflows/update-data.yml.
"""
