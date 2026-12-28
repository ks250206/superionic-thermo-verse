"""Phase equilibrium at one composition, solved on demand.

Minimise the Gibbs energy over phase amounts at fixed element amounts. Only
phases made of the composition's own elements can take part, so the problem
stays small however large the element table is.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import linprog

from .composition import Composition
from .world import T_ROOM, Phase, World

AMOUNT_EPS = 1e-9
CHECK_TOLERANCE = 1e-7


class EquilibriumError(RuntimeError):
    """The solver failed or its solution did not pass verification."""


@dataclass(frozen=True)
class PhaseAmount:
    phase: Phase
    atomic: float  # fraction of all atoms
    volume: float  # volume fraction


@dataclass(frozen=True)
class Equilibrium:
    composition: Composition
    temperature: float
    gibbs: float  # eV/atom
    phases: tuple[PhaseAmount, ...]  # largest first
    chemical_potentials: dict[str, float]  # eV/atom
    candidates: int
    # Verification residuals
    mass_residual: float
    duality_gap: float
    min_reduced_cost: float

    def log_sigma(self, mixing_penalty: float) -> float:
        """300 K conductivity of the sample quenched from ``temperature``."""
        phi = np.array([p.volume for p in self.phases])
        ls = np.array([p.phase.log_sigma for p in self.phases])
        return float(phi @ ls - mixing_penalty * (1 - phi @ phi))


def solve(world: World, composition: Composition, temperature: float = T_ROOM) -> Equilibrium:
    if not temperature > 0:
        raise ValueError("temperature must be positive (K)")
    els = composition.elements
    phases = world.phases(els)
    a = np.array([[p.composition.fraction(e) for p in phases] for e in els])
    x = np.array([composition.fraction(e) for e in els])
    g = np.array([p.gibbs(temperature) for p in phases])
    r = linprog(g, A_eq=a, b_eq=x, method="highs")
    if not r.success:
        raise EquilibriumError(f"{composition.formula}: {r.message}")
    lam, mu = r.x, r.eqlin.marginals

    mass = float(np.abs(a @ lam - x).max())
    gap = abs(float(mu @ x) - float(r.fun))
    reduced = float((g - mu @ a).min())
    if mass > CHECK_TOLERANCE or gap > CHECK_TOLERANCE or reduced < -CHECK_TOLERANCE:
        raise EquilibriumError(
            f"{composition.formula}: unverified solution "
            f"(mass {mass:.1e}, gap {gap:.1e}, reduced cost {reduced:.1e})"
        )
    active = [i for i in np.argsort(-lam, kind="stable") if lam[i] > AMOUNT_EPS]
    if len(active) > len(els):
        raise EquilibriumError(f"{composition.formula}: more phases than elements")
    volumes = np.array([lam[i] * phases[i].volume for i in active])
    volumes /= volumes.sum()
    return Equilibrium(
        composition=composition,
        temperature=temperature,
        gibbs=float(r.fun),
        phases=tuple(
            PhaseAmount(phases[i], float(lam[i]), float(v)) for i, v in zip(active, volumes)
        ),
        chemical_potentials=dict(zip(els, map(float, mu))),
        candidates=len(phases),
        mass_residual=mass,
        duality_gap=gap,
        min_reduced_cost=reduced,
    )


def energy_above_hull(world: World, phase: Phase, temperature: float = T_ROOM) -> float:
    """eV/atom by which ``phase`` lies above the equilibrium at its composition."""
    return max(0.0, phase.gibbs(temperature) - solve(world, phase.composition, temperature).gibbs)
