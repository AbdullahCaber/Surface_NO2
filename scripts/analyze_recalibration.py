"""Experiment E (shift mitigation): correct leave-country predictions with k local stations.

Needs the leave-country predictions on this computer:

    python scripts/run_scenarios.py configs/scenarios/h1_leave_country_lgbm.yaml --force
    python scripts/analyze_recalibration.py

Writes results/exp_e/: draws.csv (every draw), by_country.csv, overall.csv, summary.md.
"""

import pandas as pd

from no2.config import ROOT
from no2.evaluation.markdown import md_table
from no2.evaluation.recalibration import overall, recalibrate, summarize_recalibration

RESULTS = ROOT / "results"
OUT = RESULTS / "exp_e"


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    pred = pd.read_parquet(RESULTS / "h1_leave_country_lgbm" / "predictions.parquet")
    pred = pred[pred["part"] == "test"].reset_index(drop=True)
    draws = recalibrate(pred)
    draws.to_csv(OUT / "draws.csv", index=False, lineterminator="\n")
    by_country = summarize_recalibration(draws)
    by_country.to_csv(OUT / "by_country.csv", index=False, lineterminator="\n")
    total = overall(draws)
    total.to_csv(OUT / "overall.csv", index=False, lineterminator="\n")

    md = ["# Experiment E: recalibration with k stations of the target country\n\n",
          "Leave-country LightGBM predictions. k stations of the held-out country are used to "
          "fit a correction (offset: subtract their mean error; linear: y = a + b * pred), "
          "which is applied to the other stations of that country. Metrics are on those other "
          "stations, mean over 50 random draws of the k stations.\n\n",
          "## All countries (each country counts once)\n\n",
          md_table(total, ["k", "method", "rmse_before", "rmse_after", "r2_before", "r2_after",
                           "abs_bias_before", "abs_bias_after", "share_improved"]),
          "\n## By country, offset correction\n\n",
          md_table(by_country[by_country["method"] == "offset"],
                   ["country", "k", "rmse_before", "rmse_after", "rmse_after_p10",
                    "rmse_after_p90", "bias_before", "bias_after", "share_improved"])]
    (OUT / "summary.md").write_text("".join(md), encoding="utf-8", newline="\n")
    print("".join(md[:5]))


if __name__ == "__main__":
    main()
