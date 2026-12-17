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
- **EEA:** no account.

## Data

- Period: 2022-01-01 → today − 7 days. Pilot countries: DE, NL, BE, FR, IT, ES, PL.
  Settings in `configs/sources.yaml`.
- `data/` is not in git. Processed parquet files are shared via Google Drive / GitHub Release.

```bash
python scripts/eea.py download        # hourly NO2 + station metadata
python scripts/eea.py process         # -> data/interim/eea_station_day.parquet
python scripts/s5p.py download        # Sentinel-5P at the stations (needs the EEA table)
python scripts/s5p.py process         # -> data/interim/s5p_station_day.parquet
python scripts/era5_gee.py download   # ERA5 at the stations via Earth Engine (needs the EEA table)
python scripts/era5_gee.py process    # -> data/interim/era5_station_day.parquet
python scripts/static.py              # -> data/interim/static.parquet (WorldCover, NDVI, DEM)
python scripts/build.py               # -> data/processed/station_day/ + report.txt
```

After this first full run, new days come with one command:

```bash
python scripts/update.py --dry-run    # show the window it would recompute
python scripts/update.py              # EEA unverified + S5P + ERA5 + new stations' static + build
```

It recomputes the last 30 days (`--refresh-days`) because unverified EEA values are revised
and Earth Engine adds late days, and rewrites only the affected years of `station_day/`.
When the EEA publishes a new verified year, run `eea.py download` and `eea.py process` fully.

ERA5 used to be downloaded from the Copernicus Climate Data Store (CDS); its queue made
that impractical, so the CDS code was removed. It is in the git history: find the commit
with `git log --oneline -- src/no2/sources/era5.py` and restore it with
`git checkout <commit>^ -- src/no2/sources/era5.py scripts/download_era5.py`.

## Weekly update (GitHub Actions)

`.github/workflows/update-data.yml` runs `scripts/update.py` every Monday (and on the
"Run workflow" button). The data lives in the release `data-latest`:
`data-state.tar` (what the next run needs) and `station_day.zip` (the table).

Setup, once:

1. Google Cloud console, project of `EE_PROJECT` -> IAM & Admin -> Service accounts ->
   Create (e.g. `no2-updater`); roles *Earth Engine Resource Viewer* and
   *Service Usage Consumer*. Then Keys -> Add key -> JSON.
2. GitHub repo -> Settings -> Secrets and variables -> Actions:
   secret `EE_SERVICE_ACCOUNT_KEY` = the whole JSON file; variable `EE_PROJECT` = the
   project id. Delete the downloaded JSON afterwards (never commit it).
3. On the computer with the data:
   `python scripts/state.py pack data-state.tar` and
   `python scripts/state.py table station_day.zip`.
   GitHub -> Releases -> Draft a new release, tag `data-latest`, upload both files, publish.
4. Actions -> update-data -> Run workflow, to test.

## Experiments

Each experiment is a YAML file in `configs/scenarios/`. A result goes into the report
only if it was produced from such a file; metrics are saved to `results/<scenario>/`.

Final-report experiments (instructor feedback: separate location, station type and
satellite version). `scripts/make_scenarios.py` writes `configs/scenarios/exp_*/`.

| | Question | Run | Analyse |
|---|---|---|---|
| A | Are errors larger at traffic/urban stations, with location held fixed? | `h1_*_lgbm` (needs `predictions.parquet` on this computer) | `analyze_station_type.py` |
| B | Which location (static) feature makes random splits optimistic? | `exp_b/` | `experiment_tables.py` |
| C | Is the temporal bias a trend or a processor-version change? | `h1_random_station_lgbm`, `exp_c/` | `analyze_versions.py` |
| D | Does meteorology transfer better than static features (H3)? Plus the proposal's linear-on-S5P baseline | `exp_d/` | `experiment_tables.py` |
| E | Do a few stations of a new country fix the country bias? (shift mitigation) | `h1_leave_country_lgbm` (predictions) | `analyze_recalibration.py` |
| F | Does local context (100/300 m land cover; station type as upper bound) reduce the transfer error? | `static.py --local`, `build.py`, `exp_f/` | `experiment_tables.py` |
| G | Do the conclusions hold for the 24-hour mean target? | `exp_g/` | `experiment_tables.py` |

Paired station bootstrap of the main claims (95 % intervals): `python scripts/bootstrap_comparisons.py` (lists the runs whose predictions are missing).

```bash
python scripts/run_scenarios.py "configs/scenarios/h1_*_lgbm.yaml" --force   # A, C
python scripts/run_scenarios.py "configs/scenarios/exp_c/*.yaml"
python scripts/analyze_station_type.py && python scripts/analyze_versions.py
python scripts/analyze_recalibration.py                                      # E
python scripts/run_scenarios.py "configs/scenarios/exp_[bd]/*.yaml"         # B, D
python scripts/experiment_tables.py
```

`run_scenarios.py` skips a scenario whose results (with predictions) already exist, so an
interrupted batch can be started again with the same command.

## Working rules

1. No direct pushes to `main`. One issue → one branch → one PR, reviewed by the other person.
2. CI (ruff + pytest) must pass. Tests never touch the network.
3. Secrets (`.env`, service-account JSON) are never committed.
4. Schema changes only through a PR both of you approve.
