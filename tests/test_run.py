import dataclasses
import json

import numpy as np
import pandas as pd
import pytest
from fixtures.synthetic import make_station_day, write_station_day_tree

from no2.config import ROOT
from no2.run import main, run
from no2.scenario import load_scenario

SCENARIO_DIR = ROOT / "configs" / "scenarios"
FAST_LGBM = {"n_estimators": 20}


@pytest.fixture(scope="module")
def data_dir(tmp_path_factory):
    return write_station_day_tree(make_station_day(), tmp_path_factory.mktemp("d") / "station_day")


def _scenario(name: str, data_dir, **over):
    s = load_scenario(SCENARIO_DIR / f"{name}.yaml")
    if s.model_kind == "lightgbm":
        over.setdefault("model_params", FAST_LGBM)
    return dataclasses.replace(s, data_path=data_dir, n_jobs=1, **over)


def test_random_lgbm_end_to_end(data_dir, tmp_path):
    out = run(_scenario("h1_random_lgbm", data_dir), tmp_path)

    folder = tmp_path / "h1_random_lgbm"
    saved = json.loads((folder / "metrics.json").read_text(encoding="utf-8"))
    assert saved == json.loads(json.dumps(out, allow_nan=False))
    assert saved["config"]["split"]["kind"] == "random"
    assert "ndvi" in saved["features"]["skipped"] and "elevation" in saved["features"]["skipped"]
    assert "ndvi" not in saved["features"]["used"]
    assert "s5p_no2_umol" in saved["features"]["used"]
    assert saved["rows"]["read"] == 6000 and 0 < saved["rows"]["after_filters"] < 6000
    assert set(saved["dropped"]) == {"date_range", "only_verified", "max_target", "target_notna",
                                     "s5p_notna"}
    assert "dropped_over_max_target" in saved
    assert set(saved["verified_share_by_year"]) == {"2022", "2023", "2024", "2025"}
    assert len(saved["folds"]) == 5
    assert saved["summary"]["test"]["n_folds"] == 5
    assert saved["summary"]["test"]["r2"]["mean"] > 0.3  # learns the synthetic relation

    pred = pd.read_parquet(folder / "predictions.parquet")
    assert len(pred) == saved["rows"]["after_filters"]  # every row tested exactly once
    assert {"station_id", "date", "fold", "part", "y_true", "y_pred", "season", "lat",
            "lon"} <= set(pred.columns)

    grouped = pd.read_csv(folder / "grouped_errors.csv")
    assert set(grouped["group"]) == {"country", "station_type", "station_area", "season"}


def test_temporal_reports_val_test_and_live(data_dir, tmp_path):
    out = run(_scenario("h1_temporal_linear", data_dir), tmp_path)
    assert {f["part"] for f in out["folds"]} == {"val", "test", "live"}
    assert set(out["summary"]) == {"val", "test", "live"}
    pred = pd.read_parquet(tmp_path / "h1_temporal_linear" / "predictions.parquet")
    years = pred.groupby("part")["date"].agg(lambda d: set(d.dt.year))
    assert years.to_dict() == {"live": {2026}, "test": {2025}, "val": {2024}}


def test_missing_and_all_nan_features_are_skipped_not_fatal(data_dir, tmp_path):
    df = make_station_day().drop(columns=["blh"]).assign(tree_frac=np.nan)
    path = write_station_day_tree(df, tmp_path / "data" / "station_day")
    out = run(_scenario("h1_leave_country_lgbm", path), tmp_path / "res")
    assert out["features"]["skipped"]["blh"] == "not in table"
    assert out["features"]["skipped"]["tree_frac"] == "all values NaN"
    assert "blh" not in out["features"]["used"] and "wind_speed" in out["features"]["used"]
    assert [f["fold"] for f in out["folds"]] == ["DE", "IT", "NL"]


def test_cli_with_overrides(data_dir, tmp_path, capsys):
    code = main([str(SCENARIO_DIR / "h1_spatial_block_mean.yaml"),
                 "--data-path", str(data_dir), "--results-dir", str(tmp_path)])
    assert code == 0
    assert (tmp_path / "h1_spatial_block_mean" / "metrics.json").exists()


def test_cli_reports_config_errors(tmp_path, capsys):
    bad = tmp_path / "bad.yaml"
    bad.write_text("name: bad\n", encoding="utf-8")
    assert main([str(bad)]) == 2
    assert "data_path" in capsys.readouterr().err
