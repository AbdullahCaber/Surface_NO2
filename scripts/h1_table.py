"""Summary table from results/<prefix>_*/metrics.json (prefix h1 or prelim).

Rows: split (temporal gives a test row and a live row). Columns: model, RMSE and R2 as
mean ± std over folds, and the number of skipped features.

    python scripts/h1_table.py                       # -> results/h1_table.md + h1_table.csv
    python scripts/h1_table.py --prefix prelim       # -> results/prelim_table.md + .csv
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
    parser.add_argument("--prefix", default="h1", help="result folder prefix, e.g. h1 or prelim")
    parser.add_argument("--results-dir", type=Path, default=ROOT / "results")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")

    files = sorted(args.results_dir.glob(f"{args.prefix}_*/metrics.json"))
    if not files:
        print(f"error: no {args.prefix}_*/metrics.json under {args.results_dir}", file=sys.stderr)
        return 2
    runs = [json.loads(f.read_text(encoding="utf-8")) for f in files]
    try:
        long, wide = h1_table(runs)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    md = to_markdown(wide)
    out = args.results_dir / f"{args.prefix}_table"
    out.with_suffix(".md").write_text(md, encoding="utf-8", newline="\n")
    long.to_csv(out.with_suffix(".csv"), index=False, lineterminator="\n")
    logging.info("%d scenarios -> %s.md / .csv", len(files), out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
