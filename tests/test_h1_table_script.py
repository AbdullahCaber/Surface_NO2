import json
import subprocess
import sys

from no2.config import ROOT

SCRIPT = ROOT / "scripts" / "h1_table.py"


def _write(folder, split, model):
    folder.mkdir(parents=True)
    metrics = {
        "scenario": folder.name,
        "config": {"split": {"kind": split}, "model": {"kind": model}},
        "features": {"skipped": {}},
        "summary": {"test": {"n_folds": 5, "rmse": {"mean": 5.0, "std": 0.1},
                             "r2": {"mean": 0.5, "std": 0.01}}},
    }
    (folder / "metrics.json").write_text(json.dumps(metrics), encoding="utf-8")


def _run(*args):
    return subprocess.run([sys.executable, str(SCRIPT), *args], capture_output=True,
                          text=True, encoding="utf-8")


def test_prefix_selects_the_result_folders(tmp_path):
    _write(tmp_path / "h1_random_lgbm", "random", "lightgbm")
    _write(tmp_path / "prelim_random_mean", "random", "mean")
    _write(tmp_path / "prelim_leave_country_mean", "leave_country", "mean")

    done = _run("--prefix", "prelim", "--results-dir", str(tmp_path))
    assert done.returncode == 0, done.stderr
    md = (tmp_path / "prelim_table.md").read_text(encoding="utf-8")
    assert "leave_country" in md and "lgbm" not in md
    assert (tmp_path / "prelim_table.csv").exists()
    assert not (tmp_path / "h1_table.md").exists()


def test_duplicates_give_an_error_message_not_a_traceback(tmp_path):
    _write(tmp_path / "h1_random_lgbm", "random", "lightgbm")
    _write(tmp_path / "h1_random_lgbm_old", "random", "lightgbm")
    done = _run("--results-dir", str(tmp_path))
    assert done.returncode == 2
    assert "h1_random_lgbm_old" in done.stderr and "Traceback" not in done.stderr


def test_no_results_gives_an_error_message(tmp_path):
    done = _run("--prefix", "prelim", "--results-dir", str(tmp_path))
    assert done.returncode == 2 and "prelim_" in done.stderr
