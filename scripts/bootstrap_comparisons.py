"""Paired station bootstrap for the claims of the report (95 % intervals, 1000 resamples).

    python scripts/bootstrap_comparisons.py

Needs predictions.parquet of every run named below on this computer. Missing runs are listed
with the command that makes them (run_scenarios.py skips runs that already have predictions).
Writes results/bootstrap/comparisons.csv and summary.md.
"""

import pandas as pd

from no2.config import ROOT
from no2.evaluation.bootstrap import paired_bootstrap
from no2.evaluation.markdown import md_table

RESULTS = ROOT / "results"
OUT = RESULTS / "bootstrap"
TRANSFER = ["random_station", "spatial_block", "leave_country"]

# (claim, run A, run B): the table reports B - A
COMPARISONS = (
    [("H1: random split is optimistic", "h1_random_lgbm", f"h1_{s}_lgbm") for s in TRANSFER]
    + [("LightGBM vs linear", f"h1_{s}_linear", f"h1_{s}_lgbm")
       for s in ["random", *TRANSFER]]
    + [("static features (B)", f"abl_{s}_lgbm", f"h1_{s}_lgbm") for s in ["random", *TRANSFER]]
    + [("local 100/300 m (F)", f"h1_{s}_lgbm", f"f_{s}_local") for s in ["random", *TRANSFER]]
    + [("station type, upper bound (F)", f"h1_{s}_lgbm", f"f_{s}_type")
       for s in ["random", *TRANSFER]]
    + [("meteorology vs static (H3)", f"d_{s}_s5p_static", f"d_{s}_s5p_met")
       for s in ["random", *TRANSFER]]
)


def load(name: str) -> pd.DataFrame | None:
    path = RESULTS / name / "predictions.parquet"
    if not path.exists():
        return None
    p = pd.read_parquet(path, columns=["station_id", "part", "y_true", "y_pred"])
    return p[p["part"] == "test"]


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    cache: dict[str, pd.DataFrame | None] = {}
    rows, missing = [], set()
    for claim, a, b in COMPARISONS:
        for name in (a, b):
            if name not in cache:
                cache[name] = load(name)
            if cache[name] is None:
                missing.add(name)
        if cache[a] is None or cache[b] is None:
            continue
        res = paired_bootstrap(cache[a], cache[b])
        rows.append(res.assign(claim=claim, a=a, b=b, a_value=res["a"], b_value=res["b"]))
        print(f"{claim}: {a} -> {b} done")
    if missing:
        print("\nno predictions for:", " ".join(sorted(missing)))
        paths = []
        for m in sorted(missing):
            found = sorted((ROOT / "configs" / "scenarios").rglob(f"{m}.yaml"))
            paths.append(str(found[0].relative_to(ROOT)) if found else f"<{m}.yaml?>")
        print("make them with:\n  python scripts/run_scenarios.py " + " ".join(paths))
    if not rows:
        return
    df = pd.concat(rows, ignore_index=True)
    df = df[["claim", "a", "b", "metric", "a_value", "b_value", "diff", "ci_low", "ci_high",
             "significant", "n_stations"]]
    df.to_csv(OUT / "comparisons.csv", index=False, lineterminator="\n")
    md = ["# Paired station bootstrap (B - A, 95 % interval, 1000 resamples of stations)\n\n",
          md_table(df[df["metric"].isin(["r2", "rmse"])],
                   ["claim", "a", "b", "metric", "a_value", "b_value", "diff", "ci_low",
                    "ci_high", "significant"])]
    (OUT / "summary.md").write_text("".join(md), encoding="utf-8", newline="\n")
    print("".join(md))


if __name__ == "__main__":
    main()
