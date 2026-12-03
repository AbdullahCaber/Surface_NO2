# Surface NO₂ Generalization (AID202 · P16)

**Question:** How well do models that estimate ground-level NO₂ from Sentinel-5P
generalize to unseen locations, periods and countries, and which inputs help?

Team: Abdullah Caber · Koray Solakoğlu

## Pipeline

```
EEA stations ─┐
Sentinel-5P ──┤
ERA5 ─────────┼─► build/ ─► station_day table ─► features ─► splits ─► models ─► evaluation
Static layers ┘            (src/no2/schema.py)
```

The `station_day` table (one row = one station on one day) is the contract between
the data side and the model side. Its columns are defined in `src/no2/schema.py`;
every table is checked with `no2.schema.validate()`.

| Folder | Owner |
| --- | --- |
| `src/no2/sources/`, `src/no2/build/`, `scripts/update.py` | Abdullah |
| `src/no2/features/`, `splits/`, `models/`, `evaluation/`, `run.py` | Koray |

## Setup

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e ".[data,ml,dev]"
cp .env.example .env                                 # set EE_PROJECT
pytest -q                                            # should pass offline
```

Accounts needed for downloading (not for tests):

- **Earth Engine:** a Google Cloud project registered for noncommercial use; run
  `earthengine authenticate` once.
- **CDS (ERA5):** `~/.cdsapirc` with your token, and the ERA5 licence accepted on the
  dataset page.
- **EEA:** no account.

## Data

- Period: 2022-01-01 → today − 7 days. Pilot countries: DE, NL, BE, FR, IT, ES, PL.
  Settings in `configs/sources.yaml`.
- `data/` is not in git. Processed parquet files are shared via Google Drive / GitHub Release.

```bash
python scripts/download_era5.py    # month by month, safe to stop and restart
python scripts/eea.py download     # hourly NO2 + station metadata
python scripts/eea.py process      # -> data/interim/eea_station_day.parquet
python scripts/s5p.py download     # Sentinel-5P at the stations (needs the EEA table)
python scripts/s5p.py process      # -> data/interim/s5p_station_day.parquet
python scripts/build.py            # -> data/processed/station_day/ + report.txt
```

## Experiments

Each experiment is a YAML file in `configs/scenarios/`. A result goes into the report
only if it was produced from such a file; metrics are saved to `results/<scenario>/`.

## Working rules

1. No direct pushes to `main`. One issue → one branch → one PR, reviewed by the other person.
2. CI (ruff + pytest) must pass. Tests never touch the network.
3. Secrets (`.env`, `.cdsapirc`, service-account JSON) are never committed.
4. Schema changes only through a PR both of you approve.
