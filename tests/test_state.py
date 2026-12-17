import importlib.util
import json
import sys
import tarfile
import types

import pandas as pd
import pytest

from no2.config import ROOT


@pytest.fixture
def state():
    spec = importlib.util.spec_from_file_location("state_script", ROOT / "scripts" / "state.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def make_data(root):
    (root / "data" / "interim").mkdir(parents=True)
    (root / "data" / "raw" / "s5p").mkdir(parents=True)
    (root / "data" / "raw" / "eea" / "unverified").mkdir(parents=True)
    days = pd.DataFrame({"date": pd.to_datetime(["2026-11-29", "2026-11-30"])})
    for name in ["eea", "s5p", "era5"]:
        days.to_parquet(root / "data" / "interim" / f"{name}_station_day.parquet")
    days.to_parquet(root / "data" / "raw" / "s5p" / "s5p_2026_11.parquet")
    (root / "data" / "raw" / "eea" / "metadata.csv").write_text("a,b\n1,2\n")
    (root / "data" / "raw" / "eea" / "unverified" / "big.parquet").write_text("x")


def test_pack_unpack_roundtrip(state, tmp_path):
    src, dst = tmp_path / "src", tmp_path / "dst"
    make_data(src)
    archive = tmp_path / "s.tar"
    state.pack(archive, src)
    names = tarfile.open(archive).getnames()
    assert "data/raw/eea/metadata.csv" in names
    assert not any("unverified" in n for n in names)  # downloaded again by update.py
    dst.mkdir()
    assert state.unpack(archive, dst) == len(names)
    assert (dst / "data" / "raw" / "s5p" / "s5p_2026_11.parquet").exists()


def test_unpack_refuses_paths_outside_data(state, tmp_path):
    bad = tmp_path / "bad.tar"
    evil = tmp_path / "evil.txt"
    evil.write_text("x")
    with tarfile.open(bad, "w") as tar:
        tar.add(evil, arcname="../evil.txt")
    with pytest.raises(SystemExit, match="unexpected entry"):
        state.unpack(bad, tmp_path / "root")


def test_notes_list_last_days(state, tmp_path):
    make_data(tmp_path)
    state.notes(tmp_path / "n.md", tmp_path)
    text = (tmp_path / "n.md").read_text()
    assert "- eea: 2026-11-30" in text and "- era5: 2026-11-30" in text


def test_gee_init_uses_service_account(monkeypatch):
    calls = {}
    fake = types.SimpleNamespace(
        ServiceAccountCredentials=lambda email, key_data: ("creds", email),
        Initialize=lambda *a, **k: calls.update(args=a, kwargs=k))
    monkeypatch.setitem(sys.modules, "ee", fake)
    monkeypatch.delenv("EE_PROJECT", raising=False)
    key = json.dumps({"client_email": "bot@p.iam.gserviceaccount.com", "project_id": "p"})
    monkeypatch.setenv("EE_SERVICE_ACCOUNT_KEY", key)
    from no2.sources import gee
    monkeypatch.setattr(gee, "ROOT", ROOT / "nonexistent")  # no .env
    gee.init()
    assert calls["args"] == (("creds", "bot@p.iam.gserviceaccount.com"),)
    assert calls["kwargs"] == {"project": "p"}
