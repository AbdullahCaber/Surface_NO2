import math

from no2.evaluation.tables import h1_table, to_markdown


def _metrics(split: str, model: str, parts: dict) -> dict:
    summary = {
        part: {"n_folds": 5, "rmse": {"mean": r, "std": 0.5}, "r2": {"mean": q, "std": math.nan}}
        for part, (r, q) in parts.items()
    }
    return {"config": {"split": {"kind": split}, "model": {"kind": model}}, "summary": summary}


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
    assert list(wide.columns) == ["mean RMSE", "mean R²", "lgbm RMSE", "lgbm R²"]
    assert wide.loc["random", "lgbm RMSE"] == "5.00 ± 0.50"
    assert wide.loc["temporal (live)", "lgbm R²"] == "0.50"  # std unknown: no ±
    assert wide.loc["temporal (test)", "mean RMSE"] == "–"


def test_markdown_has_header_and_rows():
    _, wide = h1_table([_metrics("leave_country", "linear", {"test": (9.0, 0.3)})])
    md = to_markdown(wide)
    lines = md.strip().splitlines()
    assert lines[0].startswith("| split |") and "linear RMSE" in lines[0]
    assert lines[1].startswith("| ---")
    assert lines[2].startswith("| leave_country |")
