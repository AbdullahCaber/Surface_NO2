from pathlib import Path

import pytest
import yaml

from no2.config import ROOT
from no2.scenario import ConfigError, Scenario, load_scenario, parse_scenario

SCENARIO_DIR = ROOT / "configs" / "scenarios"


def _base(**over) -> dict:
    cfg = {
        "name": "t",
        "data_path": "data/processed/station_day",
        "target": "no2_overpass",
        "feature_set": "full",
        "split": {"kind": "random", "n_folds": 5},
        "model": {"kind": "lightgbm", "params": {}},
        "seed": 0,
    }
    cfg.update(over)
    return cfg


def test_defaults_are_filled():
    s = parse_scenario(_base())
    assert isinstance(s, Scenario)
    assert s.n_jobs == 8
    assert (s.filters.date_start, s.filters.date_end, s.filters.only_verified) == (
        "2022-01-01", "2025-12-31", True)
    assert s.data_path == ROOT / "data/processed/station_day"


def test_yaml_dates_may_be_unquoted():
    s = parse_scenario(_base(filters={"date_start": yaml.safe_load("2023-01-01")}))
    assert s.filters.date_start == "2023-01-01"


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"target": "no2"}, "target"),
        ({"feature_set": "all"}, "feature_set"),
        ({"split": {"kind": "random", "n_folds": 1}}, "n_folds"),
        ({"split": {"kind": "spatial_block", "block_km": 50}}, "buffer_km"),
        ({"split": {"kind": "random", "test_size": 0.2}}, "test_size"),
        ({"model": {"kind": "xgboost"}}, "model.kind"),
        ({"seed": "zero"}, "seed"),
        ({"n_jobs": 0}, "n_jobs"),
        ({"filters": {"only_verified": "yes"}}, "only_verified"),
        ({"filters": {"date_start": "2023-13-01"}}, "date_start"),
        ({"filters": {"date_start": "2025-01-01", "date_end": "2024-01-01"}}, "date_end"),
        ({"featrues": "full"}, "featrues"),
    ],
)
def test_bad_fields_give_clear_errors(change, message):
    with pytest.raises(ConfigError, match=message):
        parse_scenario(_base(**change))


def test_missing_fields_are_all_listed():
    with pytest.raises(ConfigError) as err:
        parse_scenario({"name": "x"})
    for field in ["data_path", "target", "feature_set", "split", "model"]:
        assert field in str(err.value)


def test_temporal_years_must_be_disjoint_and_inside_the_date_range():
    split = {"kind": "temporal", "train_years": [2022, 2023], "val_years": [2024],
             "test_years": [2025], "live_years": [2026]}
    with pytest.raises(ConfigError, match="2026"):
        parse_scenario(_base(split=split))  # default date_end 2025-12-31 cuts the live year
    ok = parse_scenario(_base(split=split, filters={"date_end": "2026-12-31"}))
    assert ok.split_params["live_years"] == [2026]
    overlapping = {**split, "test_years": [2024]}
    with pytest.raises(ConfigError, match="overlap"):
        parse_scenario(_base(split=overlapping, filters={"date_end": "2026-12-31"}))


def test_default_year_lists_are_not_shared_between_scenarios():
    split = {"kind": "temporal", "train_years": [2022], "test_years": [2023]}
    a = parse_scenario(_base(split=split))
    b = parse_scenario(_base(split=split))
    assert a.split_params["live_years"] == []
    assert a.split_params["live_years"] is not b.split_params["live_years"]
    a.split_params["live_years"].append(2099)
    assert parse_scenario(_base(split=split)).split_params["live_years"] == []


def test_load_scenario_reads_a_file(tmp_path):
    path = Path(tmp_path) / "x.yaml"
    path.write_text(yaml.safe_dump(_base(name="x")), encoding="utf-8")
    assert load_scenario(path).name == "x"
    with pytest.raises(ConfigError, match="not found"):
        load_scenario(tmp_path / "missing.yaml")


def test_name_must_match_the_file_name(tmp_path):
    path = Path(tmp_path) / "y.yaml"
    path.write_text(yaml.safe_dump(_base(name="x")), encoding="utf-8")
    with pytest.raises(ConfigError, match="file name"):
        load_scenario(path)


SPLITS = ["random", "random_station", "spatial_block", "temporal", "leave_country"]
MODELS = {"mean": "mean", "linear": "linear", "lgbm": "lightgbm"}


def test_all_15_h1_scenarios_exist_and_load():
    files = sorted(SCENARIO_DIR.glob("h1_*.yaml"))
    expected = {f"h1_{s}_{m}" for s in SPLITS for m in MODELS}
    assert {f.stem for f in files} == expected | {"h1_spatial_block-sens300_lgbm"}
    files = [f for f in files if f.stem in expected]
    for f in files:
        s = load_scenario(f)
        split, model = f.stem[3:].rsplit("_", 1)
        assert s.split_kind == split and s.model_kind == MODELS[model]
        assert s.target == "no2_overpass" and s.feature_set == "full"
        assert s.data_path == ROOT / "data" / "processed" / "station_day"
        assert s.filters.only_verified is False and s.filters.max_target == 500
        if split == "spatial_block":
            assert s.split_params["block_km"] == 300 and s.split_params["buffer_km"] == 150
            assert "variogram" in f.read_text(encoding="utf-8")
        if split == "temporal":
            assert s.split_params == {"train_years": [2022, 2023], "val_years": [2024],
                                      "test_years": [2025], "live_years": [2026]}


def test_all_18_prelim_scenarios_exist_and_load_from_the_subfolder():
    files = sorted((SCENARIO_DIR / "prelim").glob("prelim_*.yaml"))
    variants = SPLITS + ["temporal-unverified"]
    assert {f.stem for f in files} == {f"prelim_{s}_{m}" for s in variants for m in MODELS}
    for f in files:
        s = load_scenario(f)
        split, model = f.stem[len("prelim_"):].rsplit("_", 1)
        assert s.name == f.stem
        assert s.split_kind == split.split("-")[0] and s.model_kind == MODELS[model]
        assert s.filters.only_verified == (split != "temporal-unverified")
        if split.startswith("temporal"):
            twin = load_scenario(SCENARIO_DIR / "prelim" / f"prelim_temporal_{model}.yaml")
            assert s.split_params == twin.split_params
            assert s.filters.date_end == twin.filters.date_end
        assert s.feature_set == "s5p_cal" and s.target == "no2_overpass"
        assert s.data_path == ROOT / "data" / "scratch" / "station_day_s5p"


def test_max_target_filter_is_read_and_checked():
    s = parse_scenario(_base(filters={"max_target": 300}))
    assert s.filters.max_target == 300
    assert s.to_dict()["filters"]["max_target"] == 300
    with pytest.raises(ConfigError, match="max_target"):
        parse_scenario(_base(filters={"max_target": -1}))
    with pytest.raises(ConfigError, match="max_target"):
        parse_scenario(_base(filters={"max_target": "high"}))


def test_spatial_sensitivity_scenario_differs_only_in_buffer():
    sens = load_scenario(SCENARIO_DIR / "h1_spatial_block-sens300_lgbm.yaml")
    main = load_scenario(SCENARIO_DIR / "h1_spatial_block_lgbm.yaml")
    assert sens.split_params == {**main.split_params, "buffer_km": 300}
    assert sens.to_dict() | {"name": "", "split": None} == main.to_dict() | {"name": "",
                                                                            "split": None}


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf")])
def test_max_target_rejects_nan_and_inf(bad):
    with pytest.raises(ConfigError, match="max_target"):
        parse_scenario(_base(filters={"max_target": bad}))


def test_max_target_nan_from_yaml_is_rejected(tmp_path):
    import yaml

    raw = yaml.safe_load("filters:\n  max_target: .nan\n")
    with pytest.raises(ConfigError, match="max_target"):
        parse_scenario(_base(filters=raw["filters"]))


ABL_SPLITS = ["random", "random_station", "spatial_block", "leave_country"]


def test_all_4_ablation_scenarios_exist_and_load():
    files = sorted((SCENARIO_DIR / "ablation").glob("abl_*.yaml"))
    assert {f.stem for f in files} == {f"abl_{s}_lgbm" for s in ABL_SPLITS}
    for f in files:
        s = load_scenario(f)
        h1 = load_scenario(SCENARIO_DIR / f"h1_{s.split_kind}_lgbm.yaml")
        assert s.feature_set == "no_static" and s.model_kind == "lightgbm"
        assert s.filters.only_verified is False and s.filters.max_target == 500
        # same as the h1 lgbm run except the feature set
        assert s.to_dict() | {"name": "", "feature_set": ""} == h1.to_dict() | {
            "name": "", "feature_set": ""}
        if s.split_kind == "spatial_block":
            assert (s.split_params["block_km"], s.split_params["buffer_km"]) == (300, 150)
