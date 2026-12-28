"""Sections of a world: which phases coexist where, for people to look at.

A pseudo-ternary section maps a triangle of compositions at one temperature, a
pseudo-binary one maps composition against temperature. Phase boundaries can be
curved, so the map is sampled: a triangle mesh is labelled with the coexisting
phases, refined where a mesh edge hides a third region, and every crossing of a
boundary is located by bisection. Regions thinner than the finest mesh can be
missed.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Hashable, Sequence
from dataclasses import dataclass
from fractions import Fraction as F

import numpy as np

from .composition import Composition, CompositionError, valence_assignments
from .elements import ELEMENTS, ordered
from .equilibrium import Equilibrium, System
from .world import World

Label = tuple[str, ...]  # series of the coexisting phases, sorted
Loop = np.ndarray  # closed outline, vertices x 2

_TRACE = 2e-4  # atomic fraction below which a phase does not count
_REFINEMENTS = 2
_BISECTIONS = 6
_TOLERANCE = 3e-6  # eV/atom; enough for a picture


@dataclass(frozen=True)
class Region:
    phases: Label
    outline: tuple[Loop, ...]  # fill with the even-odd rule


@dataclass(frozen=True)
class SectionPoint:
    """A phase composition that lies in the section."""

    series: str
    at: tuple[float, ...]  # end-member fractions
    log_sigma: float


@dataclass(frozen=True)
class Section:
    members: tuple[Composition, ...]
    temperatures: tuple[float, float]
    regions: tuple[Region, ...]
    points: tuple[SectionPoint, ...]


class Plane:
    """Maps between compositions and end-member fractions (formula units)."""

    def __init__(self, members: Sequence[Composition]):
        self.members = tuple(members)
        self.elements = ordered(e for m in members for e in m.elements)
        self.matrix = np.array(
            [[float(m.amounts.get(e, 0)) for m in members] for e in self.elements]
        )
        scaled = self.matrix / self.matrix.sum(axis=0)
        if len(members) > len(self.elements) or np.linalg.svd(scaled, compute_uv=False)[-1] < 1e-6:
            raise CompositionError("end members must be independent compositions")
        self._inverse = np.linalg.pinv(self.matrix)

    def composition(self, w: np.ndarray) -> Composition:
        amounts = self.matrix @ w
        return Composition({e: F(float(n)) for e, n in zip(self.elements, amounts)})

    def locate(self, c: Composition) -> np.ndarray | None:
        """End-member fractions of ``c``, or None when it is not in the section."""
        if not set(c.elements) <= set(self.elements):
            return None
        x = np.array([c.fraction(e) for e in self.elements])
        w = self._inverse @ x
        if np.abs(self.matrix @ w - x).max() > 1e-5 or w.min() < -1e-5 * w.sum():
            return None
        w = np.maximum(w, 0)
        return w / w.sum()


def ternary_section(
    world: World,
    members: Sequence[Composition],
    temperature: float,
    method: str = "solid_state",
    divisions: int = 32,
) -> Section:
    """Triangle at one temperature. Outlines are in (second, third) member fractions."""
    if len(members) != 3:
        raise CompositionError("a ternary section needs three end members")
    plane = Plane(members)
    system = System(world, plane.elements, temperature, method, _TOLERANCE)
    points: dict[Hashable, SectionPoint] = {}

    def label(p: np.ndarray) -> Label:
        w = np.clip([1 - p[0] - p[1], p[0], p[1]], 0, None)
        eq = system.solve(plane.composition(w))
        _collect(points, plane, eq)
        return _label(eq)

    n = divisions
    corners = [(i, j) for i in range(n + 1) for j in range(n + 1 - i)]
    index = {corner: k for k, corner in enumerate(corners)}
    vertices = np.array(corners) / n
    triangles = [
        (index[i, j], index[i + 1, j], index[i, j + 1]) for i in range(n) for j in range(n - i)
    ] + [
        (index[i + 1, j], index[i + 1, j + 1], index[i, j + 1])
        for i in range(n)
        for j in range(n - 1 - i)
    ]
    regions = _map_regions(vertices, triangles, label)
    return Section(plane.members, (temperature, temperature), regions, tuple(points.values()))


def temperature_section(
    world: World,
    members: Sequence[Composition],
    t_min: float,
    t_max: float,
    method: str = "solid_state",
    columns: int = 24,
    rows: int = 24,
) -> Section:
    """Composition against temperature. Outlines are in (second member fraction, K)."""
    if len(members) != 2:
        raise CompositionError("a temperature section needs two end members")
    if not 0 < t_min < t_max:
        raise ValueError("temperatures must be positive and increasing")
    plane = Plane(members)
    systems: dict[float, System] = {}

    def label(p: np.ndarray) -> Label:
        t = float(p[1])
        if t not in systems:
            systems[t] = System(
                world, plane.elements, t_min + t * (t_max - t_min), method, _TOLERANCE
            )
        w = np.clip([1 - p[0], p[0]], 0, None)
        return _label(systems[t].solve(plane.composition(w)))

    vertices = np.array(
        [(i / columns, j / rows) for j in range(rows + 1) for i in range(columns + 1)]
    )
    triangles = []
    for j in range(rows):
        for i in range(columns):
            a = j * (columns + 1) + i
            b, c, d = a + 1, a + columns + 1, a + columns + 2
            triangles += [(a, b, d), (a, d, c)]
    scale = np.array([1.0, t_max - t_min])
    regions = tuple(
        Region(r.phases, tuple(o * scale + (0, t_min) for o in r.outline))
        for r in _map_regions(vertices, triangles, label)
    )
    return Section(plane.members, (t_min, t_max), regions, ())


def _label(eq: Equilibrium) -> Label:
    return tuple(sorted({p.phase.series for p in eq.phases if p.atomic > _TRACE}))


def _collect(points: dict[Hashable, SectionPoint], plane: Plane, eq: Equilibrium) -> None:
    for p in eq.phases:
        w = plane.locate(p.phase.composition) if p.atomic > _TRACE else None
        if w is not None:
            key = (p.phase.series, *np.round(w, 2))
            at = tuple(map(float, w))
            points.setdefault(key, SectionPoint(p.phase.series, at, p.phase.log_sigma))


def _map_regions(
    vertices: np.ndarray, triangles: list[tuple[int, int, int]], label: Callable[..., Label]
) -> tuple[Region, ...]:
    """Outline the regions of equal label over a triangle mesh of the unit square."""
    points = [np.array(v) for v in vertices]
    labels = [label(v) for v in points]
    middles: dict[tuple[int, int], int] = {}

    def middle(a: int, b: int) -> int | None:
        """Vertex halfway along an edge if it shows a label that neither end has."""
        key = (min(a, b), max(a, b))
        if key not in middles:
            p = (points[a] + points[b]) / 2
            found = label(p)
            middles[key] = -1
            if found not in (labels[a], labels[b]):
                middles[key] = len(points)
                points.append(p)
                labels.append(found)
        return middles[key] if middles[key] >= 0 else None

    for _ in range(_REFINEMENTS):
        finer = []
        for a, b, c in triangles:
            if labels[a] == labels[b] == labels[c]:
                finer.append((a, b, c))
                continue
            finer += _split((a, b, c), (middle(a, b), middle(b, c), middle(c, a)))
        triangles = finer

    crossings: dict[tuple[int, int], int] = {}

    def crossing(a: int, b: int) -> int:
        key = (min(a, b), max(a, b))
        if key not in crossings:
            low, high = points[key[0]], points[key[1]]
            for _ in range(_BISECTIONS):
                p = (low + high) / 2
                if label(p) == labels[key[0]]:
                    low = p
                else:
                    high = p
            crossings[key] = len(points)
            points.append((low + high) / 2)
        return crossings[key]

    edges: dict[Label, set[tuple[int, int]]] = defaultdict(set)

    def fill(name: Label, polygon: Sequence[int]) -> None:
        """Add a cell; shared edges run both ways and cancel, leaving the outline."""
        for e in zip(polygon, (*polygon[1:], polygon[0])):
            if e[::-1] in edges[name]:
                edges[name].remove(e[::-1])
            else:
                edges[name].add(e)

    for t in triangles:
        names = [labels[v] for v in t]
        if len(set(names)) == 1:
            fill(names[0], t)
        elif len(set(names)) == 2:
            k = next(i for i in range(3) if names.count(names[i]) == 1)
            a, b, c = t[k], t[(k + 1) % 3], t[(k + 2) % 3]
            ab, ca = crossing(a, b), crossing(c, a)
            fill(labels[a], (a, ab, ca))
            fill(labels[b], (ab, b, c, ca))
        else:
            a, b, c = t
            ab, bc, ca = crossing(a, b), crossing(b, c), crossing(c, a)
            centre = len(points)
            points.append((points[ab] + points[bc] + points[ca]) / 3)
            fill(labels[a], (a, ab, centre, ca))
            fill(labels[b], (b, bc, centre, ab))
            fill(labels[c], (c, ca, centre, bc))
    return tuple(
        Region(name, _outline(e, points))
        for name, e in sorted(edges.items(), key=lambda x: x[0])
        if e
    )


def _split(t: tuple[int, int, int], m: tuple[int | None, int | None, int | None]):
    """Divide a triangle at the given edge middles (ab, bc, ca), keeping its orientation."""
    count = sum(v is not None for v in m)
    if count == 0:
        return [t]
    # Rotate so that the pattern starts at a fixed edge.
    while not (m[0] is not None and (count != 2 or m[1] is not None)):
        t, m = (t[1], t[2], t[0]), (m[1], m[2], m[0])
    (a, b, c), (ab, bc, ca) = t, m
    if count == 1:
        return [(a, ab, c), (ab, b, c)]
    if count == 2:
        return [(ab, b, bc), (a, ab, bc), (a, bc, c)]
    return [(a, ab, ca), (ab, b, bc), (ca, bc, c), (ab, bc, ca)]


def _outline(edges: set[tuple[int, int]], points: list[np.ndarray]) -> tuple[Loop, ...]:
    following: dict[int, list[int]] = defaultdict(list)
    for a, b in sorted(edges):
        following[a].append(b)
    loops = []
    while following:
        start = next(iter(following))
        loop, at = [], start
        while True:
            loop.append(points[at])
            nexts = following[at]
            step = nexts.pop()
            if not nexts:
                del following[at]
            at = step
            if at == start:
                break
        loops.append(_simplify(np.array(loop)))
    return tuple(o for o in loops if len(o) >= 3)


def _simplify(loop: Loop) -> Loop:
    """Drop vertices on straight stretches."""
    before, after = np.roll(loop, 1, axis=0), np.roll(loop, -1, axis=0)
    u, v = loop - before, after - loop
    cross = np.abs(u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0])
    return loop[cross > 1e-7]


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


def suggest_path(c: Composition) -> list[Composition] | None:
    """Two end members on a line through a composition: Li2S and everything else."""
    members = suggest_members(c)
    w = Plane(members).locate(c) if members else None
    if members is None or w is None:
        return None
    # Exact ratio of the other two members, from an element that only one of them has.
    rest: dict[str, F] = defaultdict(F)
    for m, n in _exact(members[1:], c):
        for e, k in m.amounts.items():
            rest[e] += n * k
    return [members[0], _tidy(rest)]


def _exact(members: Sequence[Composition], c: Composition) -> list[tuple[Composition, F]]:
    """Exact amounts of members whose first non-lithium, non-sulfur element is unique."""
    out = []
    for m in members:
        key = next((e for e in m.elements if e not in ("Li", "S")), None)
        if key is not None:
            out.append((m, c.amounts[key] / m.amounts[key]))
    return out


def _tidy(amounts: dict[str, F]) -> Composition:
    """Whole-number formula unit, so fractions read as moles of e.g. P2S5."""
    return Composition.parse(Composition(amounts).formula)
