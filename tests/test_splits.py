import numpy as np
import pandas as pd
import pytest
from fixtures.synthetic import make_station_day

from no2.splits import (
    Fold,
    haversine_km,
    leave_country,
    make_folds,
    random,
    random_station,
    spatial_block,
    temporal,
)


@pytest.fixture(scope="module")
def table() -> pd.DataFrame:
    return make_station_day()


def _stations(df: pd.DataFrame, idx: np.ndarray) -> set:
    return set(df["station_id"].iloc[idx])


def _check_fold_basics(fold: Fold, n_rows: int) -> None:
    assert len(fold.train_idx) > 0 and len(fold.test_idx) > 0
    assert not set(fold.train_idx) & set(fold.test_idx)
    assert fold.train_idx.max() < n_rows and fold.test_idx.max() < n_rows


def test_haversine_known_distance():
    # Berlin -> Paris is about 878 km
    assert haversine_km(52.52, 13.405, 48.857, 2.352) == pytest.approx(878, abs=5)


def test_random_rows_covers_every_row_once(table):
    folds = random(table, n_folds=5, seed=0)
    assert len(folds) == 5
    test_rows = np.concatenate([f.test_idx for f in folds])
    assert sorted(test_rows) == list(range(len(table)))
    for f in folds:
        _check_fold_basics(f, len(table))
    # row-level on purpose: stations do appear on both sides
    assert _stations(table, folds[0].train_idx) & _stations(table, folds[0].test_idx)


def test_random_is_reproducible_with_seed(table):
    a, b = random(table, seed=3), random(table, seed=3)
    c = random(table, seed=4)
    assert np.array_equal(a[0].test_idx, b[0].test_idx)
    assert not np.array_equal(a[0].test_idx, c[0].test_idx)


def test_random_station_never_shares_a_station(table):
    folds = random_station(table, n_folds=5, seed=0)
    assert len(folds) == 5
    for f in folds:
        _check_fold_basics(f, len(table))
        assert not _stations(table, f.train_idx) & _stations(table, f.test_idx)
    every_station = set().union(*(_stations(table, f.test_idx) for f in folds))
    assert every_station == set(table["station_id"])


def test_spatial_block_keeps_buffer_free_of_train_stations(table):
    buffer_km = 50
    folds = spatial_block(table, block_km=100, buffer_km=buffer_km, n_folds=5, seed=0)
    assert len(folds) == 5
    coords = table.drop_duplicates("station_id").set_index("station_id")[["lat", "lon"]]
    for f in folds:
        _check_fold_basics(f, len(table))
        train, test = _stations(table, f.train_idx), _stations(table, f.test_idx)
        assert not train & test
        a, b = coords.loc[sorted(train)], coords.loc[sorted(test)]
        dist = haversine_km(
            a["lat"].to_numpy()[:, None], a["lon"].to_numpy()[:, None],
            b["lat"].to_numpy()[None, :], b["lon"].to_numpy()[None, :],
        )
        assert dist.min() >= buffer_km


def test_spatial_block_with_bigger_buffer_has_fewer_train_rows(table):
    small = spatial_block(table, block_km=100, buffer_km=0, n_folds=5, seed=0)
    big = spatial_block(table, block_km=100, buffer_km=150, n_folds=5, seed=0)
    for s, b in zip(small, big, strict=True):
        assert np.array_equal(s.test_idx, b.test_idx)
        assert len(b.train_idx) < len(s.train_idx)


def _clustered_table() -> pd.DataFrame:
    """3 dense cities (60 stations each, one block each) + 40 scattered stations."""
    rng = np.random.default_rng(1)
    centres = [(48.0, 2.0), (52.0, 13.0), (41.0, 12.0)]
    lat = np.concatenate([rng.normal(c[0], 0.01, 60) for c in centres] + [rng.uniform(40, 55, 40)])
    lon = np.concatenate([rng.normal(c[1], 0.01, 60) for c in centres] + [rng.uniform(-5, 20, 40)])
    ids = [f"S{i:03d}" for i in range(len(lat))]
    return pd.DataFrame({"station_id": np.repeat(ids, 3), "lat": np.repeat(lat, 3),
                         "lon": np.repeat(lon, 3)})


@pytest.mark.parametrize("seed", range(10))
def test_spatial_block_spreads_big_blocks_over_folds(seed):
    df = _clustered_table()
    folds = spatial_block(df, block_km=100, buffer_km=0, n_folds=5, seed=seed)
    city_of = {f"S{i:03d}": i // 60 for i in range(180)}
    for f in folds:
        cities = {city_of.get(s) for s in _stations(df, f.test_idx)} - {None}
        assert len(cities) <= 1, f"fold {f.name} holds several dense cities: {cities}"


def test_spatial_block_folds_depend_on_seed():
    df = _clustered_table()
    a = spatial_block(df, block_km=100, buffer_km=0, n_folds=5, seed=0)
    b = spatial_block(df, block_km=100, buffer_km=0, n_folds=5, seed=1)
    assert any(not np.array_equal(x.test_idx, y.test_idx) for x, y in zip(a, b, strict=True))


def test_spatial_block_needs_enough_blocks(table):
    with pytest.raises(ValueError, match="blocks"):
        spatial_block(table, block_km=5000, buffer_km=0, n_folds=5, seed=0)


def test_temporal_years_are_disjoint(table):
    folds = temporal(table, train_years=[2022, 2023], val_years=[2024], test_years=[2025],
                     live_years=[2026])
    assert len(folds) == 1
    f = folds[0]
    years = table["date"].dt.year.to_numpy()
    parts = {"train": f.train_idx, "val": f.val_idx, "test": f.test_idx, "live": f.live_idx}
    seen = {name: set(years[idx]) for name, idx in parts.items()}
    assert seen == {"train": {2022, 2023}, "val": {2024}, "test": {2025}, "live": {2026}}
    assert set(f.parts()) == {"val", "test", "live"}


def test_temporal_overlapping_years_fail(table):
    with pytest.raises(ValueError, match="overlap"):
        temporal(table, train_years=[2022, 2023], test_years=[2023])


def test_temporal_empty_test_part_fails(table):
    with pytest.raises(ValueError, match="test"):
        temporal(table[table["date"].dt.year < 2025], train_years=[2022], test_years=[2025])


def test_temporal_empty_live_part_only_warns(table, caplog):
    with caplog.at_level("WARNING", logger="no2.splits"):
        f = temporal(table[table["date"].dt.year < 2026], train_years=[2022], test_years=[2025],
                     live_years=[2026])[0]
    assert len(f.live_idx) == 0 and "live" in caplog.text


def test_temporal_empty_part_is_allowed(table):
    f = temporal(table[table["date"].dt.year < 2026], train_years=[2022], test_years=[2025],
                 live_years=[2026])[0]
    assert len(f.live_idx) == 0
    assert f.val_idx is None and "val" not in f.parts()


def test_leave_country_holds_out_each_country_once(table):
    folds = leave_country(table)
    assert [f.name for f in folds] == ["DE", "IT", "NL"]
    for f in folds:
        _check_fold_basics(f, len(table))
        assert set(table["country"].iloc[f.test_idx]) == {f.name}
        assert f.name not in set(table["country"].iloc[f.train_idx])


def test_make_folds_dispatches_and_rejects_unknown(table):
    folds = make_folds(table, "random_station", {"n_folds": 3}, seed=1)
    assert len(folds) == 3
    with pytest.raises(ValueError, match="split"):
        make_folds(table, "by_moon_phase", {}, seed=0)


def test_indices_are_positions_not_labels(table):
    shifted = table.set_index(table.index + 10_000)
    folds = leave_country(shifted)
    assert max(f.test_idx.max() for f in folds) < len(shifted)


def _big_table(n_rows: int = 500_000, n_stations: int = 2_000) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    sizes = rng.integers(50, 450, n_stations)
    ids = np.repeat([f"S{i:04d}" for i in range(n_stations)], sizes)[:n_rows]
    return pd.DataFrame({"station_id": ids})


def test_random_station_is_fast_and_deterministic():
    import time

    df = _big_table()
    start = time.perf_counter()
    a = random_station(df, n_folds=5, seed=0)
    assert time.perf_counter() - start < 3.0
    b = random_station(df, n_folds=5, seed=0)
    c = random_station(df, n_folds=5, seed=1)
    assert all(np.array_equal(x.test_idx, y.test_idx) for x, y in zip(a, b, strict=True))
    assert any(not np.array_equal(x.test_idx, y.test_idx) for x, y in zip(a, c, strict=True))
    sizes = [len(f.test_idx) for f in a]
    assert max(sizes) / min(sizes) < 1.05  # folds balanced by rows
    assert sorted(np.concatenate([f.test_idx for f in a])) == list(range(len(df)))
