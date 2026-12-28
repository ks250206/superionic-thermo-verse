import json
from concurrent.futures import ThreadPoolExecutor

import pytest

from superionic_thermo_verse import lab as lab_module
from superionic_thermo_verse.lab import Lab, ProposalRejected
from superionic_thermo_verse.store import BudgetExhausted, RunConfig, Store


def make(budget=10, kind="anchored", seed=0, store=None, **kw):
    store = store or Store()
    run = store.create_run(RunConfig(kind, seed, budget, **kw))
    return Lab(store, run.id), store, run


def test_result_matches_the_true_equilibrium():
    lab, store, run = make(noise_sd=0.0, failure_rate=0.0)
    seen = lab.synthesize("Li10GeP2S12", 800, "known conductor")
    (p,) = store.proposals(run.id)
    assert seen["log_sigma"] == pytest.approx(p.truth["log_sigma"], abs=0.005)
    assert p.truth["phases"][0]["id"] == "lgps:Li10GeP2S12"
    assert seen["phases"] == [{"name": "unknown-01", "percent": 100}]
    assert seen["remaining"] == lab.remaining == 9
    assert p.reason == "known conductor"


def test_compositions_are_echoed_as_proposed():
    lab, store, run = make()
    assert lab.synthesize("Li5.5PS4.5Cl1.5", 800)["composition"] == "Li5.5PS4.5Cl1.5"
    assert store.proposals(run.id)[0].composition == "Li11P2S9Cl3"


def test_nothing_shown_to_agents_reveals_the_truth():
    lab, _, run = make(seed=918273645, kind="counterfactual", failure_rate=0.0)
    lab.synthesize("Li10GeP2S12", 800)
    lab.synthesize("Li5.5PS4.5Cl1.5", 400)
    lab.synthesize("Li3PS4", 420, "", "milling")
    text = json.dumps([lab.describe(), lab.experiments()])
    hidden = ("918273645", "counterfactual", "anchored", run.id, "lgps", "argyrodite", "ortho")
    assert not [w for w in (*hidden, "truth", "gibbs", "seed") if w in text]


@pytest.mark.parametrize(
    ("formula", "temperature", "message"),
    [
        ("Li3PS5", 800, "cations +8, anions -10"),
        ("Fe2S3", 800, "unsupported element: Fe"),
        ("Li3YCl6", 800, "Li and S are required"),
        ("Li7YS2Cl6", 800, "at least half"),
        ("LiNaMgCaSrBaZnCdS", 800, "more than 8"),
        ("Li3PS4", 100, "temperature must be"),
        ("Li3PS4", float("nan"), "temperature must be"),
        ("Li3(PS4)", 800, "cannot read"),
        ("Li" * 100, 800, "longer than"),
    ],
)
def test_bad_proposals_are_free_but_recorded(formula, temperature, message):
    lab, store, run = make()
    with pytest.raises(ProposalRejected, match=message.replace("+", r"\+")):
        lab.synthesize(formula, temperature)
    assert lab.remaining == 10
    assert lab.experiments() == []
    (p,) = store.proposals(run.id)
    assert (p.status, p.experiment) == ("rejected", None)


def test_method_is_checked_recorded_and_changes_the_sample():
    lab, store, run = make(noise_sd=0.0, failure_rate=0.0)
    with pytest.raises(ProposalRejected, match="method must be"):
        lab.synthesize("Li7P3S11", 540, "", "magic")
    milled = lab.synthesize("Li7P3S11", 540, "", "milling")
    plain = lab.synthesize("Li7P3S11", 540)
    assert (milled["method"], plain["method"]) == ("milling", "solid_state")
    assert milled["phases"] != plain["phases"]
    assert [p.method for p in store.proposals(run.id)] == ["", "milling", "solid_state"]
    glass = lab.synthesize("Li3PS4", 420, "", "milling")
    assert glass["phases"] == [{"name": "amorphous", "percent": 100}]


def test_one_label_per_structure_type():
    """Diffraction shows the structure; the exact composition stays hidden."""
    lab, _, _ = make(noise_sd=0.0, failure_rate=0.0)
    a = lab.synthesize("Li10GeP2S12", 800)["phases"]
    b = lab.synthesize("Li9.9Ge0.9P2.1S12", 800)["phases"]
    assert a == b == [{"name": "unknown-01", "percent": 100}]


def test_budget_is_never_exceeded_by_parallel_calls():
    lab, store, run = make(budget=5)

    def call(i):
        try:
            return lab.synthesize("Li3PS4", 500 + 10 * i)["experiment"]
        except BudgetExhausted:
            return None

    with ThreadPoolExecutor(8) as pool:
        used = [n for n in pool.map(call, range(12)) if n]
    assert sorted(used) == [1, 2, 3, 4, 5]
    assert len(store.proposals(run.id)) == 5
    assert lab.remaining == 0


def test_store_guards_the_last_slot_between_processes():
    store = Store()
    run = store.create_run(RunConfig("anchored", 0, 1))
    args = dict(formula="x", composition="x", temperature=500.0, reason="", observed={})
    store.add(run, status="ok", **args)
    with pytest.raises(BudgetExhausted):
        store.add(run, status="ok", **args)
    assert store.add(run, status="rejected", **args) is None


def test_labels_survive_a_restart(tmp_path):
    path = tmp_path / "runs.sqlite"
    lab, store, run = make(store=Store(path), failure_rate=0.0)
    first = lab.synthesize("Li10GeP2S12", 800)["phases"][0]["name"]
    other = lab.synthesize("Li6PS5Cl", 800)["phases"][0]["name"]
    store.close()
    again = Lab(Store(path), run.id)
    assert again.synthesize("Li6PS5Cl", 850)["phases"][0]["name"] == other != first
    assert again.remaining == 7


def test_methods_see_the_same_noise_but_repeats_differ():
    store = Store()
    a, b = make(store=store, failure_rate=0.0)[0], make(store=store, failure_rate=0.0)[0]
    b.synthesize("Li3PS4", 700)
    x, y = a.synthesize("Li6PS5Cl", 800), b.synthesize("Li6PS5Cl", 800)
    assert x["log_sigma"] == y["log_sigma"]
    repeats = {a.synthesize("Li6PS5Cl", 800)["log_sigma"] for _ in range(5)}
    assert len(repeats) > 1


def test_failures_cost_budget_and_hide_the_sample():
    lab, _, _ = make(budget=40, failure_rate=0.5)
    seen = [lab.synthesize("Li3PS4", 700) for _ in range(40)]
    failed = [s for s in seen if s["outcome"] == "failed"]
    assert 8 < len(failed) < 32
    assert all("log_sigma" not in s and "phases" not in s for s in failed)
    assert lab.remaining == 0


def test_conductivity_below_the_detection_limit():
    lab, _, _ = make(failure_rate=0.0)
    assert lab.synthesize("LiBa20S20.5", 800)["log_sigma"] is None


def test_other_world_version_is_refused(monkeypatch):
    _, store, run = make()
    monkeypatch.setattr(lab_module, "WORLD_VERSION", "other")
    with pytest.raises(ValueError, match="world version"):
        Lab(store, run.id)
