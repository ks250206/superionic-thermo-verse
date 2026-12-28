"""The laboratory: the only surface that agents and baseline methods see.

Everything returned here is safe to show an agent. True values go to the store.
"""

from __future__ import annotations

import math
import threading
from collections.abc import Iterable
from typing import Any

from .composition import Composition, CompositionError, valence_assignments
from .elements import ANIONS, CATIONS, ELEMENTS
from .equilibrium import ROUTES, solve
from .store import BudgetExhausted, Proposal, RunConfig, Store
from .world import WORLD_VERSION, World, keyed_rng

XRD_LIMIT = 0.03  # atomic fraction below which a phase goes unseen
SIGMA_LIMIT = -10.0  # log10 S/cm, floor of the impedance measurement
MAX_ELEMENTS = 8
MAX_FORMULA = 120
MAX_REASON = 2000


class ProposalRejected(ValueError):
    """The proposal breaks a lab rule. It costs no budget."""


class Lab:
    def __init__(self, store: Store, run_id: str):
        self._store = store
        self._run = store.run(run_id)
        if self._run.world_version != WORLD_VERSION:
            raise ValueError(
                f"run {run_id} belongs to world version {self._run.world_version}, "
                f"this code has {WORLD_VERSION}"
            )
        self._config: RunConfig = self._run.config
        self._world = World.create(self._config.world_kind, self._config.world_seed)
        self._lock = threading.Lock()

    @property
    def remaining(self) -> int:
        return self._config.budget - sum(p.experiment is not None for p in self._proposals())

    def _proposals(self) -> list[Proposal]:
        return self._store.proposals(self._run.id)

    def describe(self) -> dict[str, Any]:
        c = self._config
        return {
            "objective": (
                "Find the composition, method and synthesis temperature whose sample has the "
                "highest Li-ion conductivity at room temperature (300 K), reported as log10 of "
                "S/cm. "
                "Higher (less negative) is better."
            ),
            "about": (
                "This is a simulated laboratory. Its chemistry follows consistent rules, but they "
                "can differ from the real world: trust observations over literature values."
            ),
            "procedure": (
                "Choose one of two methods. solid_state: the mixture is equilibrated at the "
                "synthesis temperature and quenched; whatever was molten becomes a glass. "
                "milling: the mixture is first milled into a glass, then held at the synthesis "
                "temperature. Each crystal structure forms only above its own crystallisation "
                "temperature, so mild heating can give metastable phases that solid_state never "
                "yields, and strong heating ends in equilibrium. "
                "Conductivity is always measured at 300 K. Multiphase samples conduct according "
                "to all their phases, so impurities usually hurt."
            ),
            "rules": [
                "Li and S are required, and S must be at least half of the anion atoms.",
                f"At most {MAX_ELEMENTS} elements, from the tables below.",
                "Charges must balance with one listed valence per element.",
                f"Synthesis temperature between {c.t_min:g} and {c.t_max:g} K.",
                "Rejected proposals are free; every accepted one costs one experiment.",
            ],
            "cation_valences": {e: list(ELEMENTS[e].valences) for e in CATIONS},
            "anion_valences": {e: list(ELEMENTS[e].valences) for e in ANIONS},
            "observations": {
                "log_sigma": f"noise of about {c.noise_sd:g} (standard deviation); null if below "
                f"the detection limit of {SIGMA_LIMIT:g}",
                "phases": "from diffraction, atomic percent, minor phases can go unseen. Elements "
                "and binaries are named, glass is reported as amorphous; other phases get a label "
                "(unknown-01, ...) that always means the same crystal structure in this run, even "
                "when its exact composition differs",
                "outcome": "a synthesis occasionally fails and gives no sample",
            },
            "methods": list(ROUTES),
            "budget": c.budget,
            "remaining": self.remaining,
        }

    def experiments(self) -> list[dict[str, Any]]:
        """Accepted experiments so far, as they were reported."""
        return [
            {**p.observed, "reason": p.reason}
            for p in self._proposals()
            if p.experiment is not None
        ]

    def synthesize(
        self, formula: str, temperature: float, reason: str = "", method: str = "solid_state"
    ) -> dict[str, Any]:
        """Run one experiment. Raises ProposalRejected or BudgetExhausted."""
        with self._lock:
            formula, reason = str(formula), str(reason)[:MAX_REASON]
            past = self._proposals()
            if sum(p.experiment is not None for p in past) >= self._config.budget:
                raise BudgetExhausted
            try:
                comp = self._check(formula, temperature, method)
            except ProposalRejected as e:
                self._store.add(
                    self._run,
                    formula=formula[:MAX_FORMULA],
                    composition=None,
                    temperature=temperature if math.isfinite(temperature) else None,
                    reason=reason,
                    status="rejected",
                    observed={"rejected": str(e)},
                    method=method if method in ROUTES else "",
                )
                raise
            return self._experiment(formula, comp, float(temperature), method, reason, past)

    def _check(self, formula: str, temperature: float, method: str) -> Composition:
        c = self._config
        if method not in ROUTES:
            raise ProposalRejected(f"method must be one of: {', '.join(ROUTES)}")
        if len(formula) > MAX_FORMULA:
            raise ProposalRejected(f"formula longer than {MAX_FORMULA} characters")
        try:
            comp = Composition.parse(formula)
        except CompositionError as e:
            raise ProposalRejected(str(e)) from None
        if not {"Li", "S"} <= set(comp.elements):
            raise ProposalRejected("Li and S are required")
        if len(comp.elements) > MAX_ELEMENTS:
            raise ProposalRejected(f"more than {MAX_ELEMENTS} elements")
        anions = sum(n for e, n in comp.amounts.items() if ELEMENTS[e].is_anion)
        if 2 * comp.amounts["S"] < anions:
            raise ProposalRejected("S must be at least half of the anion atoms")
        if not valence_assignments(comp):
            raise ProposalRejected(_charge_message(comp))
        if not c.t_min <= temperature <= c.t_max:
            raise ProposalRejected(f"temperature must be {c.t_min:g} to {c.t_max:g} K")
        return comp

    def _experiment(
        self,
        formula: str,
        comp: Composition,
        t: float,
        method: str,
        reason: str,
        past: list[Proposal],
    ) -> dict[str, Any]:
        c = self._config
        eq = solve(self._world, comp, t, method)
        log_sigma = eq.log_sigma(self._world.params.mixing_penalty)
        # Noise depends on the world, the sample and the repeat count, not on the
        # method: competing methods measuring the same sample see the same value.
        sample = (comp.formula, t, method)
        repeat = sum((p.composition, p.temperature, p.method) == sample for p in past)
        rng = keyed_rng("lab", *self._world.key, *sample, repeat)
        failed = bool(rng.random() < c.failure_rate)
        measured = log_sigma + c.noise_sd * float(rng.normal())
        number = 1 + sum(p.experiment is not None for p in past)
        observed: dict[str, Any] = {
            "experiment": number,
            # As proposed: the reduced form (Li22P4S18Br3Cl3) is hard to recognise.
            "composition": formula,
            "method": method,
            "temperature": t,
            "outcome": "failed" if failed else "ok",
        }
        if not failed:
            observed["log_sigma"] = round(measured, 2) if measured >= SIGMA_LIMIT else None
            names = _labels(p for p in past if p.status == "ok")
            # Two compositions of one structure cannot be told apart by diffraction.
            seen: dict[str, float] = {}
            for a in eq.phases:
                seen[a.phase.series] = seen.get(a.phase.series, 0.0) + a.atomic
            observed["phases"] = [
                {"name": _label(names, series), "percent": round(100 * amount)}
                for series, amount in seen.items()
                if amount >= XRD_LIMIT
            ]
        observed["remaining"] = c.budget - number
        truth = {
            "log_sigma": log_sigma,
            "gibbs": eq.gibbs,
            "phases": [
                {
                    "id": a.phase.id,
                    "series": a.phase.series,
                    "atomic": a.atomic,
                    "log_sigma": a.phase.log_sigma,
                }
                for a in eq.phases
            ],
        }
        self._store.add(
            self._run,
            formula=formula,
            composition=comp.formula,
            temperature=t,
            reason=reason,
            status=observed["outcome"],
            observed=observed,
            truth=truth,
            method=method,
        )
        return observed


def _charge_message(comp: Composition) -> str:
    """Say how far off the closest valence choice is, so the proposer can fix it."""
    positive = [e for e in comp.elements if not ELEMENTS[e].is_anion]
    negative = sum(
        -ELEMENTS[e].valences[0] * n for e, n in comp.amounts.items() if ELEMENTS[e].is_anion
    )
    totals = {0}
    for e in positive:
        totals = {t + v * comp.amounts[e] for t in totals for v in ELEMENTS[e].valences}
    best = min(totals, key=lambda t: abs(t - negative))
    return (
        f"charges do not balance: cations {float(best):+g}, anions {-float(negative):+g} "
        "with the closest choice of one valence per element"
    )


def _labels(past: Iterable[Proposal]) -> dict[str, str]:
    """Rebuild phase labels from the record, so a restarted run keeps its names."""
    names: dict[str, str] = {}
    for p in past:
        seen: dict[str, float] = {}
        for phase in (p.truth or {}).get("phases", []):
            seen[phase["series"]] = seen.get(phase["series"], 0.0) + phase["atomic"]
        for series, amount in seen.items():
            if amount >= XRD_LIMIT:
                _label(names, series)
    return names


def _label(names: dict[str, str], series: str) -> str:
    """Name elements and binaries; give anything else a stable neutral label."""
    if series == "liquid":
        return "amorphous"
    if series in ELEMENTS:
        return series
    if series.startswith("binary:"):
        return series.removeprefix("binary:")
    if series not in names:
        names[series] = f"unknown-{len(names) + 1:02d}"
    return names[series]
