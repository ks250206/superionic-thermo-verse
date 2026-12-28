import json

import pytest
from starlette.testclient import TestClient

from superionic_thermo_verse import viewer
from superionic_thermo_verse.lab import Lab, ProposalRejected
from superionic_thermo_verse.store import RunConfig, Store
from superionic_thermo_verse.viewer import PRISM_TEMPERATURES, Sections, create_app, export_runs

SEED = 918273645


@pytest.fixture
def recorded():
    store = Store()
    run = store.create_run(RunConfig("counterfactual", SEED, 5, agent="tester", failure_rate=0.0))
    lab = Lab(store, run.id)
    lab.synthesize("Li6PS5Cl", 800, "first")
    with pytest.raises(ProposalRejected):
        lab.synthesize("Li3PS5", 800, "typo")
    lab.synthesize("Li2S", 700, "", "milling")
    return store, run


@pytest.fixture(autouse=True)
def coarse_sections(monkeypatch):
    """The geometry itself is tested in test_section.py."""
    monkeypatch.setattr(viewer, "_FINE", 5)
    monkeypatch.setattr(viewer, "_COARSE", 4)
    viewer._compute.cache_clear()
    yield
    viewer._compute.cache_clear()


@pytest.fixture
def client(recorded):
    return TestClient(create_app(recorded[0], ["testserver"], workers=0))


def test_runs_and_run(client, recorded):
    (summary,) = client.get("/api/runs.json").json()
    assert (summary["used"], summary["rejected"], summary["budget"]) == (2, 1, 5)
    assert summary["truth"]["world"] == "counterfactual"
    doc = client.get(f"/api/runs/{recorded[1].id}.json").json()
    assert [p["status"] for p in doc["proposals"]] == ["ok", "rejected", "ok"]
    assert doc["proposals"][0]["section"] == ["Li2S", "P2S5", "LiCl"]
    assert doc["proposals"][0]["path"] == ["Li2S", "Li2P2S5Cl2"]
    assert doc["proposals"][2]["section"] is None
    assert [p["method"] for p in doc["proposals"]] == ["solid_state", "solid_state", "milling"]
    assert client.get("/api/runs/nope.json").status_code == 404


def test_section(client, recorded):
    url = f"/api/runs/{recorded[1].id}/section.json"
    good = {"a": "Li2S", "b": "P2S5", "c": "LiCl", "t": 800, "coarse": True}
    r = client.get(url, params=good).json()
    assert {(e["experiment"], e["method"]) for e in r["experiments"]} == {
        (1, "solid_state"),
        (2, "milling"),
    }
    assert "binary:LiCl" in {c["series"] for c in r["compounds"]}
    assert r["temperatures"] == [800, 800]
    bads = ({"a": "Fe"}, {"b": "Li2S"}, {"t": 0}, {"t": "nan"}, {"method": "magic"})
    for bad in bads:
        assert client.get(url, params={**good, **bad}).status_code == 422, bad


def test_temperature_section(client, recorded):
    url = f"/api/runs/{recorded[1].id}/section.json"
    r = client.get(url, params={"a": "Li2S", "b": "Li2P2S5Cl2", "coarse": True}).json()
    assert r["temperatures"] == [300, 1200]
    assert [(e["experiment"], e["temperature"]) for e in r["experiments"]] == [(1, 800), (2, 700)]
    corners = [p for region in r["regions"] for o in region["outline"] for p in o]
    assert max(t for _, t in corners) == 1200


def test_sections_from_worker_processes_are_the_same(monkeypatch):
    monkeypatch.undo()  # workers start afresh, with the real grid
    key = ("anchored", 3, ("Li2S", "P2S5"), 300.0, "solid_state", True)
    pool = Sections(1)
    try:
        assert pool.geometry(*key) == Sections().geometry(*key)
    finally:
        pool.close()


def test_the_seed_is_never_served(client, recorded, tmp_path):
    store, run = recorded
    texts = [client.get(u).text for u in ("/api/runs.json", f"/api/runs/{run.id}.json")]
    export_runs(store, [run.id], tmp_path, workers=0)
    texts += [p.read_text() for p in tmp_path.rglob("*.json")]
    assert not any(str(SEED) in t for t in texts)


def test_export_matches_the_live_documents(client, recorded, tmp_path):
    store, run = recorded
    export_runs(store, [run.id], tmp_path, workers=0)
    for path in ("runs.json", f"runs/{run.id}.json"):
        assert json.loads((tmp_path / path).read_text()) == client.get(f"/api/{path}").json()
    assert json.loads((tmp_path / "meta.json").read_text())["live"] is False
    names = {p.name for p in (tmp_path / "runs" / run.id / "sections").iterdir()}
    assert names == {"1.json", "1-path.json", *(f"1-{t}.json" for t in PRISM_TEMPERATURES)}
    params = {"a": "Li2S", "b": "P2S5", "c": "LiCl", "t": 600, "coarse": True}
    live = client.get(f"/api/runs/{run.id}/section.json", params=params).json()
    assert json.loads((tmp_path / "runs" / run.id / "sections" / "1-600.json").read_text()) == live


def test_other_host_names_are_refused(recorded):
    client = TestClient(create_app(recorded[0]), base_url="http://evil.example")
    assert client.get("/api/runs.json").status_code == 400
