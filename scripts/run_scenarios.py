"""Run many scenario YAMLs one after another, skipping those that already have results.

    python scripts/run_scenarios.py configs/scenarios/exp_b/*.yaml
    python scripts/run_scenarios.py "configs/scenarios/exp_*/*.yaml"     # quotes on Windows
    python scripts/run_scenarios.py configs/scenarios/h1_*_lgbm.yaml --force

--force runs a scenario again even if results/<name>/metrics.json exists (for example to
get predictions.parquet and train_stations.json of runs made on another computer).
"""

import argparse
import glob
import logging
import time
from pathlib import Path

from no2.config import ROOT
from no2.run import run
from no2.scenario import load_scenario


def expand(patterns: list[str]) -> list[Path]:
    paths: list[Path] = []
    for pattern in patterns:
        found = sorted(glob.glob(pattern)) or sorted(glob.glob(str(ROOT / pattern)))
        if not found:
            raise SystemExit(f"no scenario matches {pattern!r}")
        paths += [Path(p) for p in found if p.endswith((".yaml", ".yml"))]
    return list(dict.fromkeys(paths))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("patterns", nargs="+")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--results-dir", type=Path, default=ROOT / "results")
    args = parser.parse_args()
    logging.basicConfig(level=logging.WARNING, format="%(asctime)s %(message)s")
    log = logging.getLogger("run_scenarios")
    log.setLevel(logging.INFO)

    paths = expand(args.patterns)
    log.info("%d scenarios", len(paths))
    for i, path in enumerate(paths, 1):
        s = load_scenario(path)
        folder = args.results_dir / s.name
        has_pred = (folder / "predictions.parquet").exists()
        if (folder / "metrics.json").exists() and has_pred and not args.force:
            log.info("[%d/%d] skip %s (results exist)", i, len(paths), s.name)
            continue
        start = time.time()
        result = run(s, args.results_dir)
        test = result["summary"].get("test", {})
        log.info("[%d/%d] %s: R2 %s, RMSE %s (%.1f min)", i, len(paths), s.name,
                 test.get("r2", {}).get("mean"), test.get("rmse", {}).get("mean"),
                 (time.time() - start) / 60)


if __name__ == "__main__":
    main()
