"""Semivariogram of a scenario's out-of-fold residuals (to choose block_km and buffer_km).

    python scripts/variogram.py h1_random_lgbm
    python scripts/variogram.py <scenario> --part test --max-km 500 --bin-km 10

Reads results/<scenario>/predictions.parquet, writes results/variogram/<scenario>.png and
.json. Logic and tests: src/no2/evaluation/variogram.py, tests/test_variogram.py.
"""

import sys

from no2.evaluation.variogram import main

if __name__ == "__main__":
    sys.exit(main())
