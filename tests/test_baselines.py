import numpy as np
import pytest

from superionic_thermo_verse.baselines import METHODS, mutate, random_recipe, run_method
from superionic_thermo_verse.evaluation import benchmark, best_trace
from superionic_thermo_verse.lab import Lab
from superionic_thermo_verse.store import Proposal, RunConfig, Store


@pytest.mark.parametrize("method", METHODS)
def test_method_spends_the_budget_without_rejections(method):
    store = Store()
    run = store.create_run(RunConfig("counterfactual", 1, 40))
    run_method(Lab(store, run.id), method, 0, 400, 1200)
    proposals = store.proposals(run.id)
    assert [p.experiment for p in proposals] == list(range(1, 41))


def test_recipes_stay_valid_under_mutation():
    rng = np.random.default_rng(0)
    r = random_recipe(rng, 400, 1200)
    for _ in range(500):
        r = mutate(rng, r, 400, 1200)
        assert r.valid and 400 <= r.temperature <= 1200


def test_methods_are_reproducible():
    def formulas():
        store = Store()
        run = store.create_run(RunConfig("anchored", 1, 30))
        run_method(Lab(store, run.id), "evolution", 7, 400, 1200)
        return [p.composition for p in store.proposals(run.id)]

    assert formulas() == formulas()


def test_best_trace_ignores_rejected_and_failed():
    def p(seq, n, status, value):
        truth = None if value is None else {"log_sigma": value}
        return Proposal(seq, n, "", "", "", 500.0, "", status, {}, truth)

    trace = best_trace(
        [p(1, 1, "ok", -5.0), p(2, None, "rejected", None), p(3, 2, "failed", -1.0),
         p(4, 3, "ok", -6.0), p(5, 4, "ok", -3.0)]
    )  # fmt: skip
    assert trace == [-5.0, -5.0, -5.0, -3.0]


def test_benchmark_records_paired_runs(tmp_path):
    path = str(tmp_path / "b.sqlite")
    traces = benchmark(path, ["random", "evolution"], "anchored", [3, 4], 10)
    assert {k: v.shape for k, v in traces.items()} == {"random": (2, 10), "evolution": (2, 10)}
    configs = [(r.config.agent, r.config.world_seed) for r in Store(path).runs()]
    assert sorted(configs) == [("evolution", 3), ("evolution", 4), ("random", 3), ("random", 4)]
