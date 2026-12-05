"""The H1 summary table: splits as rows, models as columns, RMSE and R2 as mean ± std.

Input is the list of loaded results/h1_*/metrics.json files. The temporal split gives two
rows, its test year(s) and its live year(s); its validation year is left out of the table.
"""

from __future__ import annotations

import math

import pandas as pd

SPLIT_ORDER = ["random", "random_station", "spatial_block", "temporal", "leave_country"]
MODEL_LABELS = {"mean": "mean", "linear": "linear", "lightgbm": "lgbm"}
TABLE_PARTS = {"test", "live"}
EMPTY = "–"


def _row_label(split: str, part: str) -> str:
    return f"{split} ({part})" if split == "temporal" else split


def _rows(metrics_list: list[dict]) -> list[dict]:
    rows = []
    for m in metrics_list:
        split, model = m["config"]["split"]["kind"], m["config"]["model"]["kind"]
        for part, s in m["summary"].items():
            if part not in TABLE_PARTS or (split != "temporal" and part != "test"):
                continue
            rows.append({
                "row": _row_label(split, part), "split": split, "part": part,
                "model": MODEL_LABELS.get(model, model), "scenario": m.get("scenario", ""),
                "n_skipped_features": len(m.get("features", {}).get("skipped", {})),
                "n_folds": s["n_folds"],
                "rmse_mean": s["rmse"]["mean"], "rmse_std": s["rmse"]["std"],
                "r2_mean": s["r2"]["mean"], "r2_std": s["r2"]["std"],
            })
    return rows


def _cell(mean, std) -> str:
    if mean is None or (isinstance(mean, float) and math.isnan(mean)):
        return EMPTY
    if std is None or (isinstance(std, float) and math.isnan(std)):
        return f"{mean:.2f}"
    return f"{mean:.2f} ± {std:.2f}"


def _row_order(labels) -> list[str]:
    order = []
    for split in SPLIT_ORDER:
        parts = ["test", "live"] if split == "temporal" else ["test"]
        order += [_row_label(split, p) for p in parts]
    return [r for r in order if r in set(labels)] + sorted(set(labels) - set(order))


def _check_unique(long: pd.DataFrame) -> None:
    dup = long[long.duplicated(["row", "model"], keep=False)]
    if not dup.empty:
        clashes = [
            f"{row} / {model}: {sorted(set(g['scenario']))}"
            for (row, model), g in dup.groupby(["row", "model"])
        ]
        raise ValueError(
            "several results for the same split and model (remove or rename the extra "
            "result folders): " + "; ".join(clashes)
        )


def _skipped_cell(long: pd.DataFrame, row: str, models: list[str]) -> str:
    counts = long[long["row"] == row].set_index("model")["n_skipped_features"]
    present = [m for m in models if m in counts.index]
    if counts.nunique() == 1:
        return str(int(counts.iloc[0]))
    return ", ".join(f"{m} {int(counts[m])}" for m in present)


def h1_table(metrics_list: list[dict]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(long numeric table for CSV, wide formatted table for Markdown).

    The wide table ends with "skipped features": how many features of the scenario's set
    were missing or all-NaN, one number if equal for every model of that row.
    """
    if not metrics_list:
        raise ValueError("no metrics.json results to tabulate")
    long = pd.DataFrame(_rows(metrics_list))
    if long.empty:
        names = sorted(m.get("scenario", "?") for m in metrics_list)
        raise ValueError(f"no test or live results in the scenarios {names}")
    _check_unique(long)
    models = [m for m in MODEL_LABELS.values() if m in set(long["model"])]
    wide = pd.DataFrame(index=pd.Index(_row_order(long["row"]), name="split"))
    for model in models:
        sub = long[long["model"] == model].set_index("row")
        for metric, label in [("rmse", "RMSE"), ("r2", "R²")]:
            wide[f"{model} {label}"] = [
                _cell(sub.loc[r, f"{metric}_mean"], sub.loc[r, f"{metric}_std"])
                if r in sub.index else EMPTY
                for r in wide.index
            ]
    wide["skipped features"] = [_skipped_cell(long, r, models) for r in wide.index]
    return long, wide


def to_markdown(wide: pd.DataFrame) -> str:
    header = [wide.index.name or "", *wide.columns]
    lines = ["| " + " | ".join(header) + " |", "| " + " | ".join("---" for _ in header) + " |"]
    for label, row in wide.iterrows():
        lines.append("| " + " | ".join([str(label), *map(str, row)]) + " |")
    return "\n".join(lines) + "\n"
