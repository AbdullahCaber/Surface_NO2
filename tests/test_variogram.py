import json

import numpy as np
import pandas as pd
import pytest

from no2.evaluation.variogram import (
    _plot,
    empirical_semivariogram,
    exponential,
    fit_models,
    main,
    spherical,
    station_residuals,
)

KM_PER_DEG = 111.195


def _field(true_range_km: float, n: int = 900, side_km: float = 2500, seed: int = 0):
    """Stations in a square with a Gaussian field of exponential covariance (practical range)."""
    rng = np.random.default_rng(seed)
    x, y = rng.uniform(0, side_km, n), rng.uniform(0, side_km, n)
    h = np.hypot(x[:, None] - x[None, :], y[:, None] - y[None, :])
    cov = np.exp(-3 * h / true_range_km) + 1e-9 * np.eye(n)
    z = np.linalg.cholesky(cov) @ rng.normal(size=n)
    lat = 45 + y / KM_PER_DEG
    lon = 5 + x / (KM_PER_DEG * np.cos(np.radians(45)))
    return lat, lon, z


def test_model_shapes():
    h = np.array([0.0, 50.0, 100.0, 200.0])
    np.testing.assert_allclose(spherical(h, 1.0, 2.0, 100.0), [1.0, 1 + 2 * 0.6875, 3.0, 3.0])
    ex = exponential(h, 0.0, 1.0, 100.0)
    assert ex[0] == 0 and ex[2] == pytest.approx(1 - np.exp(-3))  # 95% of the sill at range


def test_empirical_semivariogram_by_hand():
    # three stations on a meridian, 0 / ~11 km / ~22 km apart
    lat = np.array([45.0, 45.1, 45.2])
    lon = np.array([5.0, 5.0, 5.0])
    z = np.array([0.0, 1.0, 3.0])
    bins = empirical_semivariogram(lat, lon, z, max_km=30, bin_km=10)
    pair_11 = bins[bins["n_pairs"] == 2]  # 11.1 km twice: (0,1) and (1,2)
    assert pair_11["gamma"].iloc[0] == pytest.approx(0.5 * ((1 - 0) ** 2 + (3 - 1) ** 2) / 2)
    pair_22 = bins[(bins["n_pairs"] == 1)]
    assert pair_22["gamma"].iloc[0] == pytest.approx(0.5 * 9)
    assert bins["n_pairs"].sum() == 3


@pytest.mark.parametrize("true_range", [120.0, 250.0])
def test_fit_finds_a_known_range(true_range):
    lat, lon, z = _field(true_range)
    bins = empirical_semivariogram(lat, lon, z, max_km=500, bin_km=10)
    fit = fit_models(bins, max_km=500)
    assert fit["best"] in {"spherical", "exponential"}
    best = fit["models"][fit["best"]]
    assert 0.6 * true_range < best["range_km"] < 1.6 * true_range
    assert fit["models"]["exponential"]["range_km"] == pytest.approx(true_range, rel=0.4)


def test_flat_variogram_is_flagged():
    rng = np.random.default_rng(1)
    lat, lon = rng.uniform(44, 50, 400), rng.uniform(0, 10, 400)
    bins = empirical_semivariogram(lat, lon, rng.normal(size=400), max_km=500, bin_km=10)
    fit = fit_models(bins, max_km=500)
    assert fit["meaningful"] is False


def test_station_residuals_use_one_part_and_average_per_station():
    pred = pd.DataFrame({
        "station_id": ["A", "A", "B", "B"], "lat": [45.0, 45.0, 46.0, 46.0],
        "lon": [5.0, 5.0, 6.0, 6.0], "part": ["test", "test", "test", "live"],
        "y_true": [10.0, 12.0, 5.0, 100.0], "y_pred": [9.0, 9.0, 7.0, 0.0],
    })
    out, n_dropped = station_residuals(pred, part="test")
    out = out.set_index("station_id")
    assert n_dropped == 0
    assert out.loc["A", "residual"] == pytest.approx(2.0)  # mean(10-9, 12-9)
    assert out.loc["B", "residual"] == pytest.approx(-2.0)
    assert out.loc["A", "n"] == 2


def test_main_writes_png_and_json(tmp_path):
    lat, lon, z = _field(200.0, n=300, seed=2)
    pred = pd.DataFrame({"station_id": [f"S{i}" for i in range(300)], "lat": lat, "lon": lon,
                         "part": "test", "y_true": z + 10, "y_pred": 10.0})
    folder = tmp_path / "results" / "h1_random_lgbm"
    folder.mkdir(parents=True)
    pred.to_parquet(folder / "predictions.parquet")

    code = main(["h1_random_lgbm", "--results-dir", str(tmp_path / "results")])
    assert code == 0
    out = tmp_path / "results" / "variogram"
    saved = json.loads((out / "h1_random_lgbm.json").read_text(encoding="utf-8"))
    assert saved["scenario"] == "h1_random_lgbm" and saved["n_stations"] == 300
    assert saved["n_dropped_stations"] == 0 and saved["n_nan_rows_kept_stations"] == 0
    assert saved["best"] in saved["models"] and saved["range_km"] > 0
    assert len(saved["bins"]) > 10
    assert (out / "h1_random_lgbm.png").stat().st_size > 1000


def test_main_without_predictions_fails_clearly(tmp_path, capsys):
    assert main(["h1_nothing", "--results-dir", str(tmp_path)]) == 2
    assert "predictions.parquet" in capsys.readouterr().err


@pytest.mark.parametrize("n", [40, 300])
def test_white_noise_is_never_meaningful(n):
    flagged = 0
    for seed in range(20):
        rng = np.random.default_rng(seed)
        lat, lon = rng.uniform(44, 50, n), rng.uniform(0, 10, n)
        bins = empirical_semivariogram(lat, lon, rng.normal(size=n), max_km=500, bin_km=10)
        flagged += fit_models(bins, max_km=500)["meaningful"]
    assert flagged <= 1  # at most a rare false alarm


def test_too_few_bins_is_not_meaningful():
    bins = empirical_semivariogram([45.0, 45.1, 45.2], [5.0, 5.0, 5.0], [0.0, 1.0, 3.0],
                                   max_km=30, bin_km=10)
    assert fit_models(bins, max_km=30)["meaningful"] is False


def test_fit_reports_gain_over_flat_model():
    lat, lon, z = _field(200.0, seed=3)
    fit = fit_models(empirical_semivariogram(lat, lon, z, 500, 10), 500)
    assert fit["meaningful"] is True and fit["gain_over_flat"] > 0.3


def test_main_records_nugget_share_and_the_decision(tmp_path):
    lat, lon, z = _field(200.0, n=300, seed=2)
    pred = pd.DataFrame({"station_id": [f"S{i}" for i in range(300)], "lat": lat, "lon": lon,
                         "part": "test", "y_true": z + 10, "y_pred": 10.0})
    (tmp_path / "s").mkdir()
    pred.to_parquet(tmp_path / "s" / "predictions.parquet")
    assert main(["s", "--results-dir", str(tmp_path), "--block-km", "300", "--buffer-km",
                 "150", "--reason", "capped at 300 km"]) == 0
    saved = json.loads((tmp_path / "variogram" / "s.json").read_text(encoding="utf-8"))
    assert saved["nugget_share"] == pytest.approx(1 - saved["spatial_share"])
    assert saved["decision"] == {"block_km": 300.0, "buffer_km": 150.0,
                                 "reason": "capped at 300 km"}
    assert set(saved["models"]["spherical"]) >= {"range_km", "nugget", "psill"}


def test_stations_with_nan_coordinates_or_residual_are_dropped_and_logged(caplog):
    pred = pd.DataFrame({
        "station_id": ["A", "B", "C", "D"], "lat": [45.0, np.nan, 46.0, 46.5],
        "lon": [5.0, 6.0, 6.0, 6.5], "part": "test",
        "y_true": [10.0, 5.0, 7.0, np.nan], "y_pred": [9.0, 7.0, 6.0, 1.0],
    })
    with caplog.at_level("WARNING", logger="no2.evaluation.variogram"):
        out, n_dropped = station_residuals(pred)
    assert list(out["station_id"]) == ["A", "C"]
    assert "2 stations" in caplog.text
    assert n_dropped == 2


def test_partly_nan_station_is_kept_and_its_nan_rows_are_counted():
    pred = pd.DataFrame({
        "station_id": ["A", "A", "A", "C"], "lat": [45.0, 45.0, 45.0, 46.0],
        "lon": [5.0, 5.0, 5.0, 6.0], "part": "test",
        "y_true": [10.0, 12.0, np.nan, 7.0], "y_pred": [9.0, np.nan, 1.0, 6.0],
    })
    out, n_dropped = station_residuals(pred)
    a = out.set_index("station_id").loc["A"]
    assert n_dropped == 0
    assert a["residual"] == pytest.approx(1.0)  # only the complete row
    assert a["n"] == 1 and a["n_nan"] == 2


def test_main_json_counts_dropped_stations_and_nan_rows(tmp_path):
    lat, lon, z = _field(200.0, n=300, seed=2)
    pred = pd.DataFrame({"station_id": [f"S{i}" for i in range(300)], "lat": lat, "lon": lon,
                         "part": "test", "y_true": z + 10, "y_pred": 10.0})
    pred.loc[0, "lat"] = np.nan                       # station S0: no coordinates
    extra = pred.iloc[[5, 5]].assign(y_pred=np.nan)   # station S5: two more rows, no prediction
    (tmp_path / "s").mkdir()
    pd.concat([pred, extra], ignore_index=True).to_parquet(tmp_path / "s" / "predictions.parquet")
    assert main(["s", "--results-dir", str(tmp_path)]) == 0
    saved = json.loads((tmp_path / "variogram" / "s.json").read_text(encoding="utf-8"))
    assert saved["n_dropped_stations"] == 1 and saved["n_stations"] == 299
    assert saved["n_nan_rows_kept_stations"] == 2


def test_ylim_zero_starts_the_axis_at_zero(tmp_path):
    lat, lon, z = _field(200.0, n=300, seed=2)
    pred = pd.DataFrame({"station_id": [f"S{i}" for i in range(300)], "lat": lat, "lon": lon,
                         "part": "test", "y_true": z + 10, "y_pred": 10.0})
    (tmp_path / "s").mkdir()
    pred.to_parquet(tmp_path / "s" / "predictions.parquet")
    bins = empirical_semivariogram(lat, lon, z, 500, 10)
    fit = fit_models(bins, 500)
    assert _plot(bins, fit, "t", tmp_path / "a.png", ylim_zero=True)["ylim"][0] == 0
    assert _plot(bins, fit, "t", tmp_path / "b.png", ylim_zero=False)["ylim"][0] < 0  # auto
    assert main(["s", "--results-dir", str(tmp_path), "--ylim-zero"]) == 0
    saved = json.loads((tmp_path / "variogram" / "s.json").read_text(encoding="utf-8"))
    assert saved["ylim_zero"] is True


def test_range_beyond_the_data_does_not_stretch_the_x_axis(tmp_path):
    import matplotlib.pyplot as plt

    lat, lon, z = _field(200.0, n=300, seed=2)
    bins = empirical_semivariogram(lat, lon, z, 500, 10)
    fit = fit_models(bins, 500) | {"range_km": 1000.0}
    out = _plot(bins, fit, "a long title that says the fit is not meaningful " * 2,
                tmp_path / "a.png")
    assert out["range_line"] is False and out["xlim"][1] <= 500 * 1.02
    assert _plot(bins, fit | {"range_km": 200.0}, "t", tmp_path / "b.png")["range_line"] is True
    assert plt.get_fignums() == []  # figure closed
    assert (tmp_path / "a.png").stat().st_size > 1000
