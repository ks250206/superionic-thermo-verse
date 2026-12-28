"""Phase equilibrium at one composition, solved on demand.

Minimise the Gibbs energy over phase amounts at fixed element amounts. Only
phases made of the composition's own elements can take part, so the problem
stays small however large the element table is. Solution phases enter by column
generation: a linear programme over the compositions known so far gives chemical
potentials, each solution is searched for a composition that would lower the
energy, and the loop ends when none exists.
"""

from __future__ import annotations

from dataclasses import dataclass

import highspy
import numpy as np

from .composition import Composition
from .solutions import SiteFractions, Solution, row
from .world import T_ROOM, Phase, World

AMOUNT_EPS = 1e-9
CHECK_TOLERANCE = 1e-6  # eV/atom
_PRICE_TOLERANCE = 2e-7  # eV/atom
_MAX_ROUNDS = 200
# Global search in each solution: descend from the best few of its known points.
_STARTS = 4
_START_DISTANCE = 0.15
_HOPELESS = 0.03  # eV/atom; small solutions this far above zero are skipped

ROUTES = ("solid_state", "milling")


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
    # Verification residuals
    mass_residual: float
    gap: float  # eV/atom between this energy and the proven or searched lower bound

    def log_sigma(self, mixing_penalty: float) -> float:
        """300 K conductivity of the sample quenched from ``temperature``."""
        phi = np.array([p.volume for p in self.phases])
        ls = np.array([p.phase.log_sigma for p in self.phases])
        return float(phi @ ls - mixing_penalty * (1 - phi @ phi))


@dataclass(frozen=True)
class _Column:
    solution: Solution
    y: SiteFractions
    atoms: float


class _Search:
    """Known points of one solution at one temperature, to start descents from."""

    def __init__(self, solution: Solution, temperature: float):
        self.solution = solution
        self._temperature = temperature
        self._size = 0
        width, elements = sum(solution.shape), len(solution.elements)
        self._y = np.empty((256, width))
        self._n = np.empty((256, elements))
        self._g = np.empty(256)
        self._cuts = np.cumsum(solution.shape)[:2]
        self.add(solution.samples)

    def add(self, y: SiteFractions) -> None:
        flat = np.hstack(y)
        n, g = self.solution.composition(y), self.solution.gibbs(y, self._temperature)
        end = self._size + len(flat)
        while end > len(self._g):
            self._y = np.vstack([self._y, np.empty_like(self._y)])
            self._n = np.vstack([self._n, np.empty_like(self._n)])
            self._g = np.concatenate([self._g, np.empty_like(self._g)])
        atoms = n.sum(axis=1)
        self._y[self._size : end] = flat
        self._n[self._size : end] = n / atoms[:, None]
        self._g[self._size : end] = g / atoms
        self._size = end

    def starts(self, mu: np.ndarray) -> SiteFractions | None:
        """The best points for these potentials, well apart; None if all are hopeless."""
        value = self._g[: self._size] - self._n[: self._size] @ mu
        order = np.argsort(value, kind="stable")
        if self.solution.freedom <= 3 and value[order[0]] > _HOPELESS:
            return None
        near = self._y[order]
        chosen: list[np.ndarray] = []
        while len(near) and len(chosen) < _STARTS:
            chosen.append(near[0])
            near = near[np.abs(near - near[0]).max(axis=1) > _START_DISTANCE]
        # Off the boundary, where a descent could not leave it.
        parts = np.split(np.array(chosen), self._cuts, axis=1)
        a, b, c = (0.999 * v + 0.001 / v.shape[1] for v in parts)
        return a, b, c


class System:
    """All phases of an element set at one temperature.

    Compositions of solution phases found for one sample are kept and speed up
    the next one. Results then depend on the history within the tolerance; use a
    fresh system (``solve``) where exact repeatability matters.
    """

    def __init__(
        self,
        world: World,
        elements,
        temperature: float,
        route: str = "solid_state",
        tolerance: float = _PRICE_TOLERANCE,
    ):
        if not temperature > 0:
            raise ValueError("temperature must be positive (K)")
        if route not in ROUTES:
            raise ValueError(f"unknown route: {route}")

        def forms(kind: str, elements: tuple[str, ...]) -> bool:
            # From a milled glass, only structures past their crystallisation temperature.
            return route == "solid_state" or temperature >= world.crystallisation(kind, elements)

        self.world = world
        self.temperature = temperature
        self._tolerance = tolerance
        self.elements = Composition({e: 1 for e in elements}).elements
        self.phases = [
            p for p in world.phases(self.elements) if forms(p.kind, p.composition.elements)
        ]
        self._searches = [
            _Search(s, temperature)
            for s in world.solutions(self.elements)
            if forms(s.kind, s.elements)
        ]
        self._columns: list[Phase | _Column] = []
        # Potentials already shown to be optimal, with the gain found. They hold for every
        # sample they come up for, such as all mixtures of the same coexisting phases.
        self._certified: dict[bytes, float] = {}
        self._lp = highspy.Highs()
        self._lp.setOptionValue("output_flag", False)
        self._lp.setOptionValue("presolve", "off")
        for name in ("primal_feasibility_tolerance", "dual_feasibility_tolerance"):
            self._lp.setOptionValue(name, 1e-9)
        self._rows = np.arange(len(self.elements), dtype=np.int32)
        for _ in self.elements:
            self._lp.addRow(0.0, 0.0, 0, self._rows[:0], np.zeros(0))
        for p in self.phases:
            a = np.array([p.composition.fraction(e) for e in self.elements])
            self._add(p, a, p.gibbs(temperature))
        for search in self._searches:
            self._add_points(search.solution, search.solution.vertices)

    def _add(self, column: Phase | _Column, a: np.ndarray, g: float) -> None:
        self._columns.append(column)
        self._lp.addCol(g, 0.0, highspy.kHighsInf, len(a), self._rows, a)

    def _add_points(self, s: Solution, y: SiteFractions) -> None:
        n, g = s.composition(y), s.gibbs(y, self.temperature)
        for k, atoms in enumerate(n.sum(axis=1)):
            self._add(_Column(s, row(y, k), float(atoms)), n[k] / atoms, float(g[k] / atoms))

    def _optimise(self) -> tuple[np.ndarray, np.ndarray]:
        self._lp.run()
        if self._lp.getModelStatus() != highspy.HighsModelStatus.kOptimal:
            self._lp.clearSolver()  # a warm start can stall: once more from scratch
            self._lp.run()
        if self._lp.getModelStatus() != highspy.HighsModelStatus.kOptimal:
            raise EquilibriumError(f"linear programme: {self._lp.getModelStatus()}")
        r = self._lp.getSolution()
        return np.array(r.col_value), np.array(r.row_dual)

    def _price(self, mu: np.ndarray) -> float:
        """Add compositions that lower the energy; returns the best gain (<= 0), eV/atom."""
        best = 0.0
        for search in self._searches:
            s, starts = search.solution, search.starts(mu)
            if starts is None:
                continue
            value, y = s.minima(mu, self.temperature, starts)
            value = value / s.composition(y).sum(axis=1)
            best = min(best, float(value.min()))
            kept: list[np.ndarray] = []
            for k in np.argsort(value, kind="stable"):
                if value[k] > -self._tolerance:
                    break
                flat = np.concatenate([v[k] for v in y])
                if all(np.abs(flat - other).max() > 1e-3 for other in kept):
                    kept.append(flat)
                    self._add_points(s, row(y, int(k)))
                    search.add(row(y, int(k)))
        return best

    def solve(self, composition: Composition) -> Equilibrium:
        x = np.array([composition.fraction(e) for e in self.elements])
        if abs(x.sum() - 1) > 1e-12:
            raise ValueError(f"{composition.formula} has elements outside this system")
        for i, value in enumerate(x):
            self._lp.changeRowBounds(i, value, value)
        amounts, mu = self._optimise()
        failure = "solution phases did not converge"
        for _ in range(_MAX_ROUNDS):
            key = (np.round(mu, 9) + 0.0).tobytes()
            best = self._certified.get(key)
            if best is None:
                best = self._price(mu)
            if best > -self._tolerance:
                self._certified[key] = best
                result, merged = self._result(composition, x, amounts, mu, best)
                failure = self._fault(result)
                if not failure:
                    return result
                # Merging found a composition that the search missed, or the reused
                # programme lost accuracy: take the new points in and solve afresh.
                del self._certified[key]
                for c in merged:
                    self._add_points(c.solution, c.y)
                self._lp.clearSolver()
            amounts, mu = self._optimise()
        raise EquilibriumError(f"{composition.formula}: {failure}")

    def _fault(self, eq: Equilibrium) -> str:
        """Why a result fails verification, or an empty string."""
        allowed = max(CHECK_TOLERANCE, 5 * self._tolerance)
        if eq.mass_residual > CHECK_TOLERANCE or abs(eq.gap) > allowed:
            return f"unverified solution (mass {eq.mass_residual:.1e}, gap {eq.gap:.1e})"
        if len(eq.phases) > len(self.elements):
            return "more phases than elements"
        return ""

    def _result(self, composition, x, amounts, mu, best) -> tuple[Equilibrium, list[_Column]]:
        found: list[tuple[Phase, float]] = []
        mixed: dict[int, list[tuple[float, _Column]]] = {}
        for j in np.flatnonzero(amounts > AMOUNT_EPS):
            c = self._columns[j]
            if isinstance(c, _Column):
                units = float(amounts[j]) / c.atoms
                mixed.setdefault(id(c.solution), []).append((units, c))
            else:
                found.append((c, float(amounts[j])))
        merged: list[_Column] = []
        for group in mixed.values():
            for units, c in self._merge(group):
                merged.append(c)
                found.append((self.world.instance(c.solution, c.y), units * c.atoms))
        found = [f for f in found if f[1] > 1e-7]
        found.sort(key=lambda f: -f[1])

        a = np.array([[p.composition.fraction(e) for e in self.elements] for p, _ in found])
        n = np.array([v for _, v in found])
        gibbs = float(n @ [p.gibbs(self.temperature) for p, _ in found])
        mass = float(np.abs(n @ a - x).max())
        gap = gibbs - (float(mu @ x) + min(0.0, best))
        volumes = n * [p.volume for p, _ in found]
        volumes /= volumes.sum()
        result = Equilibrium(
            composition=composition,
            temperature=self.temperature,
            gibbs=gibbs,
            phases=tuple(PhaseAmount(p, float(v), float(w)) for (p, v), w in zip(found, volumes)),
            chemical_potentials=dict(zip(self.elements, map(float, mu))),
            mass_residual=mass,
            gap=gap,
        )
        return result, merged

    def _merge(self, group: list[tuple[float, _Column]]) -> list[tuple[float, _Column]]:
        """Join neighbouring points of one phase; keep both sides of a miscibility gap.

        Two points belong together when their mixture has no higher energy.
        """
        group = sorted(group, key=lambda g: -g[0])
        out: list[tuple[float, _Column]] = []
        for units, c in group:
            for k, (other, d) in enumerate(out):
                total = units + other
                y = tuple((units * v + other * w) / total for v, w in zip(c.y, d.y))
                joined: SiteFractions = (y[0], y[1], y[2])
                t = self.temperature
                before = units * c.solution.gibbs(c.y, t) + other * c.solution.gibbs(d.y, t)
                after = total * c.solution.gibbs(joined, t)
                if after[0] <= before[0] + 1e-9:
                    atoms = float(c.solution.composition(joined).sum())
                    out[k] = (total, _Column(c.solution, joined, atoms))
                    break
            else:
                out.append((units, c))
        return out


def solve(
    world: World,
    composition: Composition,
    temperature: float = T_ROOM,
    route: str = "solid_state",
) -> Equilibrium:
    return System(world, composition.elements, temperature, route).solve(composition)


def energy_above_hull(world: World, phase: Phase, temperature: float = T_ROOM) -> float:
    """eV/atom by which ``phase`` lies above the equilibrium at its composition."""
    return max(0.0, phase.gibbs(temperature) - solve(world, phase.composition, temperature).gibbs)
