import math

import pytest

from no2.evaluation.tables import h1_table, to_markdown


def _metrics(split: str, model: str, parts: dict, skipped: int = 0, name: str = "") -> dict:
    summary = {
        part: {"n_folds": 5, "rmse": {"mean": r, "std": 0.5}, "r2": {"mean": q, "std": math.nan}}
        for part, (r, q) in parts.items()
    }
    return {
        "scenario": name or f"h1_{split}_{model}",
        "config": {"split": {"kind": split}, "model": {"kind": model}},
        "features": {"skipped": {f"f{i}": "not in table" for i in range(skipped)}},
        "summary": summary,
    }


def test_rows_are_splits_columns_are_models_and_temporal_has_test_and_live():
    runs = [
        _metrics("random", "mean", {"test": (10.0, 0.0)}),
        _metrics("random", "lightgbm", {"test": (5.0, 0.8)}),
        _metrics("temporal", "lightgbm", {"val": (6.0, 0.7), "test": (7.0, 0.6),
                                          "live": (8.0, 0.5)}),
    ]
    long, wide = h1_table(runs)

    assert set(long["row"]) == {"random", "temporal (test)", "temporal (live)"}
    assert list(wide.index) == ["random", "temporal (test)", "temporal (live)"]
    assert list(wide.columns)[:4] == ["mean RMSE", "mean R²", "lgbm RMSE", "lgbm R²"]
    assert wide.loc["random", "lgbm RMSE"] == "5.00 ± 0.50"
    assert wide.loc["temporal (live)", "lgbm R²"] == "0.50"  # std unknown: no ±
    assert wide.loc["temporal (test)", "mean RMSE"] == "–"


def test_empty_live_part_shows_a_dash():
    runs = [_metrics("temporal", "linear", {"test": (7.0, 0.6), "live": (math.nan, math.nan)})]
    _, wide = h1_table(runs)
    assert wide.loc["temporal (live)", "linear RMSE"] == "–"


def test_skipped_feature_count_column():
    same = [_metrics("random", m, {"test": (5.0, 0.5)}, skipped=2) for m in ["mean", "lightgbm"]]
    _, wide = h1_table(same)
    assert wide.loc["random", "skipped features"] == "2"

    mixed = [_metrics("random", "mean", {"test": (5.0, 0.5)}, skipped=0),
             _metrics("random", "lightgbm", {"test": (5.0, 0.5)}, skipped=3)]
    long, wide = h1_table(mixed)
    assert wide.loc["random", "skipped features"] == "mean 0, lgbm 3"
    assert sorted(long["n_skipped_features"]) == [0, 3]


def test_duplicate_split_and_model_fails_with_both_names():
    runs = [_metrics("random", "lightgbm", {"test": (5.0, 0.8)}, name="h1_random_lgbm"),
            _metrics("random", "lightgbm", {"test": (5.1, 0.8)}, name="old_random_lgbm")]
    with pytest.raises(ValueError, match="old_random_lgbm") as err:
        h1_table(runs)
    assert "'h1_random_lgbm'" in str(err.value)


@pytest.mark.parametrize("name", ["h1_random_lgbm_old", "prelim_temporal_unverified_lgbm",
                                  "h1_spatial_lgbm"])
def test_scenario_name_that_does_not_match_its_split_fails(name):
    split = "temporal" if "temporal" in name else ("spatial_block" if "spatial" in name
                                                   else "random")
    with pytest.raises(ValueError, match=name):
        h1_table([_metrics(split, "lightgbm", {"test": (5.0, 0.8)}, name=name)])


def test_empty_input_fails_clearly():
    with pytest.raises(ValueError, match="no metrics"):
        h1_table([])
    with pytest.raises(ValueError, match="no test or live"):
        h1_table([_metrics("temporal", "mean", {"val": (5.0, 0.1)})])


def test_markdown_has_header_and_rows():
    _, wide = h1_table([_metrics("leave_country", "linear", {"test": (9.0, 0.3)})])
    md = to_markdown(wide)
    lines = md.strip().splitlines()
    assert lines[0].startswith("| split |") and "linear RMSE" in lines[0]
    assert lines[1].startswith("| ---")
    assert lines[2].startswith("| leave_country |")


def test_scenario_name_variant_gets_its_own_rows():
    runs = [
        _metrics("temporal", "lightgbm", {"test": (7.0, 0.6), "live": (9.0, 0.2)},
                 name="prelim_temporal_lgbm"),
        _metrics("temporal", "lightgbm", {"test": (7.0, 0.6), "live": (8.0, 0.4)},
                 name="prelim_temporal-unverified_lgbm"),
        _metrics("random", "lightgbm", {"test": (5.0, 0.8)}, name="prelim_random_lgbm"),
    ]
    long, wide = h1_table(runs)  # no duplicate error: the variant is a different row
    assert list(wide.index) == ["random", "temporal (test)", "temporal (live)",
                                "temporal (test, unverified)", "temporal (live, unverified)"]
    assert wide.loc["temporal (live, unverified)", "lgbm RMSE"] == "8.00 ± 0.50"
    assert set(long["split"]) == {"random", "temporal", "temporal-unverified"}


def test_spatial_sensitivity_variant_is_labelled_by_its_buffer():
    runs = [_metrics("spatial_block", "lightgbm", {"test": (6.0, 0.6)}),
            _metrics("spatial_block", "lightgbm", {"test": (6.5, 0.5)},
                     name="h1_spatial_block-sens300_lgbm")]
    long, wide = h1_table(runs)
    assert list(wide.index) == ["spatial_block", "spatial_block (buffer 300)"]
