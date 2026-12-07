"""The H1 summary table: splits as rows, models as columns, RMSE and R2 as mean ± std.

Input is the list of loaded results/<prefix>_*/metrics.json files. The temporal split gives
two rows, its test year(s) and its live year(s); its validation year is left out.

The split shown is read from the scenario name <prefix>_<split>_<model>, so a variant such as
prelim_temporal-unverified_lgbm becomes its own rows "temporal (test, unverified)" and
"temporal (live, unverified)" instead of clashing with prelim_temporal_lgbm.
"""

from __future__ import annotations

import math

import pandas as pd

SPLIT_ORDER = ["random", "random_station", "spatial_block", "temporal", "leave_country"]
MODEL_LABELS = {"mean": "mean", "linear": "linear", "lightgbm": "lgbm"}
TABLE_PARTS = {"test", "live"}
EMPTY = "–"


def _split_label(m: dict) -> str:
    """'temporal-unverified' from prelim_temporal-unverified_lgbm.

    The name must be <prefix>_<split>[-variant]_<model> with <split> equal to the
    configured split kind; otherwise a ValueError names the scenario. A result without a
    scenario name falls back to the split kind.
    """
    kind = m["config"]["split"]["kind"]
    name = m.get("scenario", "")
    if not name:
        return kind
    middle = name.split("_", 1)[1].rsplit("_", 1)[0] if name.count("_") >= 2 else ""
    if middle == kind or middle.startswith(kind + "-"):
        return middle
    raise ValueError(
        f"scenario {name!r}: the name must look like <prefix>_{kind}[-variant]_<model> "
        f"because its split kind is {kind!r}"
    )


# scenario-name variant -> how the row reads in the table
VARIANT_LABELS = {"sens300": "buffer 300"}


def _row_label(split: str, part: str) -> str:
    base, _, variant = split.partition("-")
    variant = VARIANT_LABELS.get(variant, variant)
    if base == "temporal":
        return f"temporal ({part}, {variant})" if variant else f"temporal ({part})"
    return f"{base} ({variant})" if variant else base


def _rows(metrics_list: list[dict]) -> list[dict]:
    rows = []
    for m in metrics_list:
        split, model = _split_label(m), m["config"]["model"]["kind"]
        for part, s in m["summary"].items():
            if part not in TABLE_PARTS or (not split.startswith("temporal") and part != "test"):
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


def _row_order(long: pd.DataFrame) -> list[str]:
    """Known splits in SPLIT_ORDER, each followed by its variants; test before live."""
    def key(split: str, part: str) -> tuple:
        base, _, variant = split.partition("-")
        rank = SPLIT_ORDER.index(base) if base in SPLIT_ORDER else len(SPLIT_ORDER)
        return (rank, base, variant, part != "test")

    pairs = sorted(set(zip(long["split"], long["part"], strict=True)), key=lambda p: key(*p))
    return list(dict.fromkeys(_row_label(s, p) for s, p in pairs))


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
    wide = pd.DataFrame(index=pd.Index(_row_order(long), name="split"))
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
