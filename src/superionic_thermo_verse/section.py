"""Pseudo-ternary sections of a world, as exact phase regions.

Every phase is a stoichiometric compound, so each equilibrium assemblage holds
inside a cone of compositions, and its cut through the section plane is a convex
polygon. One solve per assemblage gives the whole polygon; stepping over its
edges finds the neighbours. Regions are therefore exact, not sampled on a grid.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction as F

import numpy as np

from .composition import Composition, CompositionError, valence_assignments
from .elements import ELEMENTS, ordered
from .equilibrium import solve
from .world import Phase, World

_STEP = 1e-5  # how far to step over an edge, in end-member fraction
_TOLERANCE = 1e-9
_MAX_REGIONS = 3000


@dataclass(frozen=True)
class Region:
    phases: tuple[Phase, ...]
    polygon: np.ndarray  # vertices x 3 end-member fractions (formula units)


@dataclass(frozen=True)
class Section:
    members: tuple[Composition, Composition, Composition]
    temperature: float
    regions: tuple[Region, ...]
    coverage: float  # summed polygon area / triangle area; 1 when complete


class Plane:
    """Maps between compositions and end-member fractions (formula units)."""

    def __init__(self, members: Sequence[Composition]):
        if len(members) != 3:
            raise CompositionError("a section needs three end members")
        self.members = (members[0], members[1], members[2])
        self.elements = ordered(e for m in members for e in m.elements)
        self.matrix = np.array(
            [[float(m.amounts.get(e, 0)) for m in members] for e in self.elements]
        )
        scaled = self.matrix / self.matrix.sum(axis=0)
        if np.linalg.svd(scaled, compute_uv=False)[-1] < 1e-6:
            raise CompositionError("end members must be three independent compositions")

    def composition(self, w: np.ndarray) -> Composition:
        amounts = self.matrix @ w
        return Composition({e: F(float(n)) for e, n in zip(self.elements, amounts)})

    def locate(self, c: Composition) -> np.ndarray | None:
        """End-member fractions of ``c``, or None when it is not in the triangle."""
        if not set(c.elements) <= set(self.elements):
            return None
        x = np.array([c.fraction(e) for e in self.elements])
        w, *_ = np.linalg.lstsq(self.matrix, x, rcond=None)
        if np.abs(self.matrix @ w - x).max() > 1e-6 or w.min() < -1e-6 * w.sum():
            return None
        w = np.maximum(w, 0)
        return w / w.sum()


def compute_section(world: World, members: Sequence[Composition], temperature: float) -> Section:
    plane = Plane(members)
    regions: list[Region] = []
    limits: list[np.ndarray] = []  # per region: rows L with L @ w >= 0 inside
    queue = deque([np.array([0.3127, 0.3391, 0.3482])])
    while queue and len(regions) < _MAX_REGIONS:
        w = queue.popleft()
        if any((rows @ w).min() >= -_TOLERANCE for rows in limits):
            continue
        found = _region(world, plane, w, temperature)
        if found is None:
            continue
        region, rows = found
        regions.append(region)
        limits.append(rows)
        polygon = region.polygon
        centre = polygon.mean(axis=0)
        for a, b in zip(polygon, np.roll(polygon, -1, axis=0)):
            edge = b - a
            length = np.linalg.norm(edge)
            if length < _TOLERANCE:
                continue
            middle = (a + b) / 2
            out = middle - centre
            out -= edge * (out @ edge) / length**2
            across = middle + _STEP * out / np.linalg.norm(out)
            if across.min() > _STEP / 100:
                queue.append(across)
    area = sum(_area(r.polygon) for r in regions)
    return Section(plane.members, temperature, tuple(regions), area / _area(np.eye(3)))


def _region(
    world: World, plane: Plane, w: np.ndarray, temperature: float
) -> tuple[Region, np.ndarray] | None:
    eq = solve(world, plane.composition(w), temperature)
    phases = tuple(p.phase for p in eq.phases)
    b = np.array([[p.composition.fraction(e) for p in phases] for e in plane.elements])
    # Phase amounts are linear in w wherever this assemblage is the stable one.
    rows, *_ = np.linalg.lstsq(b, plane.matrix, rcond=None)
    if np.abs(b @ rows - plane.matrix).max() > 1e-7 * plane.matrix.max():
        return None  # w sits exactly on a boundary: the set does not span the plane
    rows /= np.abs(rows).max(axis=1, keepdims=True)
    polygon = np.eye(3)
    for row in rows:
        polygon = _clip(polygon, row)
        if len(polygon) < 3:
            return None
    return Region(phases, polygon), rows


def _clip(polygon: np.ndarray, row: np.ndarray) -> np.ndarray:
    """Keep the part of a convex polygon where ``row @ w >= 0``."""
    out: list[np.ndarray] = []
    values = polygon @ row
    for i in range(len(polygon)):
        j = (i + 1) % len(polygon)
        a, b, fa, fb = polygon[i], polygon[j], values[i], values[j]
        if fa >= -1e-12:
            out.append(a)
        if (fa > 1e-12 and fb < -1e-12) or (fa < -1e-12 and fb > 1e-12):
            out.append(a + (b - a) * fa / (fa - fb))
    return np.array(out)


def _area(polygon: np.ndarray) -> float:
    x, y = polygon[:, 0], polygon[:, 1]
    return abs(float(x @ np.roll(y, -1) - y @ np.roll(x, -1))) / 2


def suggest_members(c: Composition) -> list[Composition] | None:
    """Three end members whose triangle contains an experiment's composition.

    Li2S, the framework sulfides, and either the Li salts of the other anions or
    a second framework sulfide. Several sulfides (or salts) are lumped in the
    ratio of the experiment, so that systems of any size can be cut through it.
    """
    choices = valence_assignments(c)
    if not choices or not {"Li", "S"} <= set(c.elements):
        return None
    valence = choices[0]
    metals = [e for e in c.elements if e != "Li" and not ELEMENTS[e].is_anion]
    guests = [e for e in c.elements if ELEMENTS[e].is_anion and e != "S"]

    def sulfide(parts: list[str]) -> Composition:
        amounts = {e: c.amounts[e] for e in parts}
        return _tidy({**amounts, "S": sum(valence[e] * n for e, n in amounts.items()) / F(2)})

    first = _tidy({"Li": F(2), "S": F(1)})
    if not metals:
        return None
    if guests:
        salts = {e: c.amounts[e] for e in guests}
        lithium = sum((-valence[e] * n for e, n in salts.items()), F(0))
        return [first, sulfide(metals), _tidy({"Li": lithium, **salts})]
    if len(metals) > 1:
        return [first, sulfide(metals[:-1]), sulfide(metals[-1:])]
    return [first, sulfide(metals), _tidy({"S": F(1)})]


def _tidy(amounts: dict[str, F]) -> Composition:
    """Whole-number formula unit, so fractions read as moles of e.g. P2S5."""
    return Composition.parse(Composition(amounts).formula)
