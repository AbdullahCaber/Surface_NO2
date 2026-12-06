import numpy as np
import pandas as pd
import pytest

from no2.schema import validate
from no2.sources import static_gee

STATIONS = pd.DataFrame({
    "station_id": [f"S{i:03d}" for i in range(10)],
    "lat": np.linspace(45, 55, 10), "lon": np.linspace(0, 20, 10),
})


class FakeEE:
    def __init__(self, max_batch=None):
        self.batches = []
        self.max_batch = max_batch

    def __call__(self, stations):
        self.batches.append(len(stations))
        if self.max_batch and len(stations) > self.max_batch:
            raise RuntimeError("Too many concurrent aggregations.")
        return pd.DataFrame({
            "station_id": stations["station_id"],
            "built_frac": 0.4, "tree_frac": 0.2, "ndvi": 0.35, "elevation": 120.0,
        })


def test_batches_cover_every_station_once():
    fake = FakeEE()
    out = static_gee.fetch_in_batches(fake, STATIONS, batch_size=4)
    assert fake.batches == [4, 4, 2]
    assert sorted(out["station_id"]) == sorted(STATIONS["station_id"])
    assert list(out.columns) == static_gee.OUTPUT_COLUMNS
    validate(out, partial=True)


def test_refused_batch_is_split():
    fake = FakeEE(max_batch=3)
    out = static_gee.fetch_in_batches(fake, STATIONS, batch_size=8)
    assert len(out) == 10
    assert max(n for n in fake.batches[1:]) <= 8
    assert fake.batches[0] == 8  # first try, refused, then halves


def test_single_station_failure_is_raised():
    with pytest.raises(RuntimeError):
        static_gee.fetch_in_batches(FakeEE(max_batch=0.5), STATIONS.iloc[:1], batch_size=1)


def test_missing_values_become_nan():
    raw = pd.DataFrame({"station_id": ["A"], "built_frac": [0.1]})  # e.g. no S2 scene
    out = static_gee.to_schema(raw)
    assert np.isnan(out.loc[0, "ndvi"]) and out.loc[0, "built_frac"] == 0.1
