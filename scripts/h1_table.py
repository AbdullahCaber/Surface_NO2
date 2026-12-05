"""H1 summary table from results/h1_*/metrics.json.

Rows: split (temporal gives a test row and a live row). Columns: model, RMSE and R2 as
mean ± std over folds.

    python scripts/h1_table.py                       # -> results/h1_table.md + results/h1_table.csv
    python scripts/h1_table.py --results-dir <dir>
"""

import argparse
import json
import logging
import sys
from pathlib import Path

from no2.config import ROOT
from no2.evaluation.tables import h1_table, to_markdown


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", type=Path, default=ROOT / "results")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")

    files = sorted(args.results_dir.glob("h1_*/metrics.json"))
    if not files:
        print(f"error: no h1_*/metrics.json under {args.results_dir}", file=sys.stderr)
        return 2
    runs = [json.loads(f.read_text(encoding="utf-8")) for f in files]
    long, wide = h1_table(runs)

    md = to_markdown(wide)
    (args.results_dir / "h1_table.md").write_text(md, encoding="utf-8", newline="\n")
    long.to_csv(args.results_dir / "h1_table.csv", index=False, lineterminator="\n")
    logging.info("%d scenarios -> %s", len(files), args.results_dir / "h1_table.md")
    print(md)
    return 0


if __name__ == "__main__":
    sys.exit(main())
