import json

import pytest
from starlette.testclient import TestClient

from superionic_thermo_verse.lab import Lab, ProposalRejected
from superionic_thermo_verse.store import RunConfig, Store
from superionic_thermo_verse.viewer import create_app, export_runs

SEED = 918273645


@pytest.fixture
def recorded():
    store = Store()
    run = store.create_run(RunConfig("counterfactual", SEED, 5, agent="tester", failure_rate=0.0))
    lab = Lab(store, run.id)
    lab.synthesize("Li6PS5Cl", 800, "first")
    with pytest.raises(ProposalRejected):
        lab.synthesize("Li3PS5", 800, "typo")
    lab.synthesize("Li2S", 700)
    return store, run


@pytest.fixture
def client(recorded):
    return TestClient(create_app(recorded[0], ["testserver"]))


def test_runs_and_run(client, recorded):
    (summary,) = client.get("/api/runs.json").json()
    assert (summary["used"], summary["rejected"], summary["budget"]) == (2, 1, 5)
    assert summary["truth"]["world"] == "counterfactual"
    doc = client.get(f"/api/runs/{recorded[1].id}.json").json()
    assert [p["status"] for p in doc["proposals"]] == ["ok", "rejected", "ok"]
    assert doc["proposals"][0]["section"] == ["Li2S", "P2S5", "LiCl"]
    assert doc["proposals"][2]["section"] is None
    assert client.get("/api/runs/nope.json").status_code == 404


def test_section(client, recorded):
    url = f"/api/runs/{recorded[1].id}/section.json"
    r = client.get(url, params={"a": "Li2S", "b": "P2S5", "c": "LiCl", "t": 800}).json()
    assert r["coverage"] == pytest.approx(1)
    assert {e["experiment"] for e in r["experiments"]} == {1, 2}
    assert "binary:LiCl" in {c["id"] for c in r["compounds"]}
    for bad in ({"a": "Fe"}, {"b": "Li2S"}, {"t": 0}, {"t": "nan"}):
        params = {"a": "Li2S", "b": "P2S5", "c": "LiCl", "t": 800, **bad}
        assert client.get(url, params=params).status_code == 422, bad


def test_the_seed_is_never_served(client, recorded, tmp_path):
    store, run = recorded
    texts = [client.get(u).text for u in ("/api/runs.json", f"/api/runs/{run.id}.json")]
    export_runs(store, [run.id], tmp_path)
    texts += [p.read_text() for p in tmp_path.rglob("*.json")]
    assert not any(str(SEED) in t for t in texts)


def test_export_matches_the_live_documents(client, recorded, tmp_path):
    store, run = recorded
    export_runs(store, [run.id], tmp_path)
    for path in ("runs.json", f"runs/{run.id}.json"):
        assert json.loads((tmp_path / path).read_text()) == client.get(f"/api/{path}").json()
    assert json.loads((tmp_path / "meta.json").read_text())["live"] is False
    assert [p.name for p in (tmp_path / "runs" / run.id / "sections").iterdir()] == ["1.json"]


def test_other_host_names_are_refused(recorded):
    client = TestClient(create_app(recorded[0]), base_url="http://evil.example")
    assert client.get("/api/runs.json").status_code == 400
