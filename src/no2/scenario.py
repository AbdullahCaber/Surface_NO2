"""Load and check a scenario YAML (configs/scenarios/<name>.yaml).

    name: h1_random_lgbm                 # must equal the file name
    data_path: data/processed/station_day  # relative to the repo root, or absolute
    target: no2_overpass                 # no2_overpass | no2_daily
    feature_set: full                    # s5p | s5p_met | full
    filters:                             # optional, these are the defaults
      date_start: "2022-01-01"
      date_end: "2025-12-31"
      only_verified: true
      max_target: 500                    # ug/m3; rows above it (either target) are dropped
    split:
      kind: random                       # random | random_station | spatial_block | temporal
      n_folds: 5                         #   | leave_country; parameters depend on the kind
    model:
      kind: lightgbm                     # mean | linear | lightgbm
      params: {}
    seed: 0
    n_jobs: 8                            # optional, default 8

Every problem is collected and raised together as one ConfigError.
"""

from __future__ import annotations

import datetime as dt
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from no2.config import ROOT
from no2.features import FEATURE_SETS
from no2.io import Filters
from no2.models import MODEL_KINDS

TARGETS = ("no2_overpass", "no2_daily")
REQUIRED = object()
TOP_LEVEL = {"name", "data_path", "target", "feature_set", "filters", "split", "model", "seed",
             "n_jobs"}

# kind -> {param: (check, default)}; check is one of "folds", "km", "years"
SPLIT_PARAMS: dict[str, dict[str, tuple[str, Any]]] = {
    "random": {"n_folds": ("folds", 5)},
    "random_station": {"n_folds": ("folds", 5)},
    "spatial_block": {"block_km": ("km", REQUIRED), "buffer_km": ("km", REQUIRED),
                      "n_folds": ("folds", 5)},
    "temporal": {"train_years": ("years", REQUIRED), "test_years": ("years", REQUIRED),
                 "val_years": ("years", []), "live_years": ("years", [])},
    "leave_country": {},
}


class ConfigError(ValueError):
    """A scenario YAML is missing a field or has a wrong value."""


@dataclass(frozen=True)
class Scenario:
    name: str
    data_path: Path
    target: str
    feature_set: str
    split_kind: str
    model_kind: str
    filters: Filters = field(default_factory=Filters)
    split_params: dict[str, Any] = field(default_factory=dict)
    model_params: dict[str, Any] = field(default_factory=dict)
    seed: int = 0
    n_jobs: int = 8

    def to_dict(self) -> dict[str, Any]:
        """The resolved configuration, in YAML layout (stored in metrics.json)."""
        return {
            "name": self.name, "data_path": str(self.data_path), "target": self.target,
            "feature_set": self.feature_set,
            "filters": {"date_start": self.filters.date_start, "date_end": self.filters.date_end,
                        "only_verified": self.filters.only_verified,
                        "max_target": self.filters.max_target,
                        "s5p_versions": (list(self.filters.s5p_versions)
                                         if self.filters.s5p_versions else None)},
            "split": {"kind": self.split_kind, **self.split_params},
            "model": {"kind": self.model_kind, "params": dict(self.model_params)},
            "seed": self.seed, "n_jobs": self.n_jobs,
        }


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _check_param(kind: str, value: Any) -> str | None:
    if kind == "folds" and not (_is_int(value) and value >= 2):
        return "must be an integer >= 2"
    if kind == "km" and not (isinstance(value, int | float) and not isinstance(value, bool)
                             and value >= 0):
        return "must be a number >= 0"
    if kind == "years" and not (isinstance(value, list) and all(_is_int(y) for y in value)):
        return "must be a list of years, e.g. [2022, 2023]"
    return None


def _parse_split(raw: Any, problems: list[str]) -> tuple[str, dict[str, Any]]:
    if not isinstance(raw, dict) or raw.get("kind") not in SPLIT_PARAMS:
        problems.append(f"split.kind must be one of {list(SPLIT_PARAMS)}")
        return "", {}
    kind, spec = raw["kind"], SPLIT_PARAMS[raw["kind"]]
    params: dict[str, Any] = {}
    for key in sorted(set(raw) - {"kind"} - set(spec)):
        problems.append(f"split.{key} is not a parameter of {kind} (allowed: {list(spec)})")
    for key, (check, default) in spec.items():
        if key not in raw:
            if default is REQUIRED:
                problems.append(f"split.{key} is required for {kind}")
            else:
                params[key] = list(default) if isinstance(default, list) else default
            continue
        error = _check_param(check, raw[key])
        if error:
            problems.append(f"split.{key} {error}")
        else:
            params[key] = raw[key]
    return kind, params


def _parse_date(raw: Any, key: str, default: str, problems: list[str]) -> str:
    value = raw.get(key, default)
    if isinstance(value, dt.date):
        return value.isoformat()
    try:
        return dt.date.fromisoformat(str(value)).isoformat()
    except ValueError:
        problems.append(f"filters.{key} must be a date like 2022-01-01, got {value!r}")
        return default


def _parse_filters(raw: Any, problems: list[str]) -> Filters:
    raw = raw or {}
    base = Filters()
    if not isinstance(raw, dict):
        problems.append("filters must be a mapping")
        return base
    for key in sorted(set(raw) - {"date_start", "date_end", "only_verified", "max_target",
                                  "s5p_versions"}):
        problems.append(f"filters.{key} is not a known filter")
    start = _parse_date(raw, "date_start", base.date_start, problems)
    end = _parse_date(raw, "date_end", base.date_end, problems)
    if start > end:
        problems.append(f"filters.date_end {end} is before date_start {start}")
    only_verified = raw.get("only_verified", base.only_verified)
    if not isinstance(only_verified, bool):
        problems.append(f"filters.only_verified must be true or false, got {only_verified!r}")
        only_verified = base.only_verified
    max_target = raw.get("max_target", base.max_target)
    if (isinstance(max_target, bool) or not isinstance(max_target, int | float)
            or not math.isfinite(max_target) or max_target <= 0):
        problems.append(
            f"filters.max_target must be a finite number > 0 (ug/m3), got {max_target!r}"
        )
        max_target = base.max_target
    versions = raw.get("s5p_versions")
    if versions is not None:
        if not (isinstance(versions, list) and versions
                and all(isinstance(v, str | int | float) and not isinstance(v, bool)
                        for v in versions)):
            problems.append(f"filters.s5p_versions must be a list like [\"2.8\"], got {versions!r}")
            versions = None
        else:
            versions = tuple(str(v) for v in versions)
    return Filters(date_start=start, date_end=end, only_verified=only_verified,
                   max_target=float(max_target), s5p_versions=versions)


def _check_temporal(params: dict, filters: Filters, problems: list[str]) -> None:
    seen: dict[int, str] = {}
    first, last = int(filters.date_start[:4]), int(filters.date_end[:4])
    for key in ["train_years", "val_years", "test_years", "live_years"]:
        for year in params.get(key, []):
            if year in seen:
                problems.append(f"split: year {year} is in {seen[year]} and {key}; parts overlap")
            seen[year] = key
            if not first <= year <= last:
                problems.append(f"split.{key}: year {year} is outside filters "
                                f"date_start..date_end ({filters.date_start}..{filters.date_end})")


def _parse_model(raw: Any, problems: list[str]) -> tuple[str, dict]:
    if not isinstance(raw, dict) or raw.get("kind") not in MODEL_KINDS:
        problems.append(f"model.kind must be one of {list(MODEL_KINDS)}")
        return "", {}
    params = raw.get("params") or {}
    if not isinstance(params, dict):
        problems.append("model.params must be a mapping")
        params = {}
    for key in sorted(set(raw) - {"kind", "params"}):
        problems.append(f"model.{key} is not known (put model settings under model.params)")
    return raw["kind"], dict(params)


def _parse_top(raw: dict, problems: list[str]) -> dict[str, Any]:
    for key in sorted(set(raw) - TOP_LEVEL):
        problems.append(f"unknown field {key!r} (known: {sorted(TOP_LEVEL)})")
    for key in ["name", "data_path", "target", "feature_set", "split", "model"]:
        if key not in raw:
            problems.append(f"missing required field {key!r}")
    if "target" in raw and raw["target"] not in TARGETS:
        problems.append(f"target must be one of {list(TARGETS)}, got {raw['target']!r}")
    if "feature_set" in raw and raw["feature_set"] not in FEATURE_SETS:
        problems.append(f"feature_set must be one of {list(FEATURE_SETS)}")
    seed, n_jobs = raw.get("seed", 0), raw.get("n_jobs", 8)
    if not _is_int(seed):
        problems.append(f"seed must be an integer, got {seed!r}")
    if not (_is_int(n_jobs) and (n_jobs >= 1 or n_jobs == -1)):
        problems.append(f"n_jobs must be a positive integer or -1, got {n_jobs!r}")
    return {"seed": seed, "n_jobs": n_jobs}


def parse_scenario(raw: Any) -> Scenario:
    if not isinstance(raw, dict):
        raise ConfigError("a scenario YAML must be a mapping of fields")
    problems: list[str] = []
    top = _parse_top(raw, problems)
    filters = _parse_filters(raw.get("filters"), problems)
    split_kind, split_params = _parse_split(raw.get("split"), problems) if "split" in raw else (
        "", {})
    if split_kind == "temporal":
        _check_temporal(split_params, filters, problems)
    model_kind, model_params = _parse_model(raw.get("model"), problems) if "model" in raw else (
        "", {})
    if problems:
        raise ConfigError("scenario problems:\n- " + "\n- ".join(problems))

    data_path = Path(raw["data_path"])
    return Scenario(
        name=str(raw["name"]), data_path=data_path if data_path.is_absolute() else ROOT / data_path,
        target=raw["target"], feature_set=raw["feature_set"], filters=filters,
        split_kind=split_kind, split_params=split_params,
        model_kind=model_kind, model_params=model_params, **top,
    )


def load_scenario(path: Path | str) -> Scenario:
    path = Path(path)
    if not path.is_file():
        raise ConfigError(f"scenario file not found: {path}")
    with open(path, encoding="utf-8") as f:
        scenario = parse_scenario(yaml.safe_load(f))
    if scenario.name != path.stem:
        raise ConfigError(f"name {scenario.name!r} must equal the file name {path.stem!r}")
    return scenario
