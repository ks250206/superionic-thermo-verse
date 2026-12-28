"""Scoring with true values. For people and reports, never for agents."""

from __future__ import annotations

import os
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from contextlib import closing
from multiprocessing import get_context

import numpy as np

from .baselines import run_method
from .lab import Lab
from .store import Proposal, RunConfig, Store
from .world import LOG_SIGMA_FLOOR


def best_trace(proposals: Sequence[Proposal]) -> list[float]:
    """True log sigma of the best real sample after each experiment."""
    best, out = LOG_SIGMA_FLOOR, []
    for p in proposals:
        if p.experiment is None:
            continue
        if p.status == "ok" and p.truth:
            best = max(best, p.truth["log_sigma"])
        out.append(best)
    return out


def _one(job: tuple[str, RunConfig, int]) -> str:
    path, config, seed = job
    with closing(Store(path)) as store:
        run = store.create_run(config)
        run_method(Lab(store, run.id), config.agent, seed, config.t_min, config.t_max)
    return run.id


def benchmark(
    path: str, methods: Sequence[str], world_kind: str, seeds: Sequence[int], budget: int
) -> dict[str, np.ndarray]:
    """Run every method on every world; returns best_trace arrays (world x experiment)."""
    jobs = [
        (path, RunConfig(world_kind, s, budget, agent=m, note="benchmark"), s)
        for m in methods
        for s in seeds
    ]
    with closing(Store(path)):
        pass  # create the schema once, before the workers race for it
    workers = min(len(jobs), os.cpu_count() or 1)
    with ProcessPoolExecutor(workers, mp_context=get_context("spawn")) as pool:
        ids = list(pool.map(_one, jobs))
    with closing(Store(path)) as store:
        traces = [best_trace(store.proposals(i)) for i in ids]
    return {m: np.array(traces[i * len(seeds) :][: len(seeds)]) for i, m in enumerate(methods)}
