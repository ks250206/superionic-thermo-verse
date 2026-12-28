"""Structure prototypes: which phases can exist in an element set.

A prototype puts ions that fit (valence, coordination) on its sites and fixes
the mobile-ion content by charge balance. Structures whose sites are shared by
several elements are solutions with continuous mixing; the others are line
compounds. This module decides stoichiometry only; energies and conductivities
belong to a world.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from dataclasses import dataclass
from fractions import Fraction as F

from .composition import Composition
from .elements import CHALCOGENS, ELEMENTS, HALIDES

Cations = tuple[tuple[str, int, F], ...]  # (element, valence, amount)
Anions = tuple[tuple[str, F], ...]


@dataclass(frozen=True)
class Candidate:
    """A line compound."""

    prototype: str
    cations: Cations
    anions: Anions
    framework_radius: float = 0.0

    @property
    def composition(self) -> Composition:
        return Composition(_amounts(self.cations, self.anions))

    @property
    def charge(self) -> F:
        return _charge(self.cations, self.anions)


@dataclass(frozen=True)
class SolutionSpec:
    """A structure with shared sites: framework, chalcogen and free-anion site."""

    prototype: str
    framework: tuple[tuple[str, int], ...]  # (element, valence) that fit the cation site
    chalcogens: tuple[str, ...]
    free: tuple[str, ...]  # anions sharing the third site; empty if there is none
    multiplicity: tuple[F, F, F]
    end_member: Callable[[tuple[str, int], str, str | None], tuple[Cations, Anions]]


def _amounts(cations: Cations, anions: Anions) -> dict[str, F]:
    out: dict[str, F] = {}
    for e, n in [(e, n) for e, _, n in cations] + list(anions):
        out[e] = out.get(e, F(0)) + n
    return out


def _charge(cations: Cations, anions: Anions) -> F:
    return sum((v * n for _, v, n in cations), F(0)) + sum(
        (ELEMENTS[e].valences[0] * n for e, n in anions), F(0)
    )


def _tetrahedral_valence(element: str) -> int | None:
    vs = [i.valence for i in ELEMENTS[element].ions if i.tetrahedral]
    return vs[0] if vs else None


def _octahedral_valence(element: str, valences: tuple[int, ...]) -> int | None:
    vs = [i.valence for i in ELEMENTS[element].ions if i.octahedral and i.valence in valences]
    return vs[0] if vs else None


def _balanced(mobile: str, fixed: Cations, anions: Anions) -> tuple[Cations, Anions]:
    """Add the monovalent mobile ion that makes the formula unit neutral."""
    lithium = -_charge(fixed, anions)
    return ((mobile, 1, lithium), *fixed), tuple((a, n) for a, n in anions if n)


def _split(elements: tuple[str, ...]) -> tuple[str | None, tuple[str, ...], tuple[str, ...]]:
    """(mobile ion, other cations, anions); no mobile ion if it is not unique."""
    cations = tuple(e for e in elements if not ELEMENTS[e].is_anion)
    mobiles = [m for m in ("Li", "Na") if m in cations]
    mobile = mobiles[0] if len(mobiles) == 1 else None
    others = tuple(c for c in cations if c != mobile)
    return mobile, others, tuple(e for e in elements if ELEMENTS[e].is_anion)


def solutions(elements: tuple[str, ...]) -> Iterator[SolutionSpec]:
    """Solution phases made of ``elements`` (canonical order), each with all that fit."""
    a, others, anions = _split(elements)
    if a is None:
        return
    chalcogens = tuple(x for x in anions if x in CHALCOGENS)
    halides = tuple(x for x in anions if x in HALIDES)
    large = tuple(x for x in halides if x != "F")
    tetrahedral = tuple((m, v) for m in others if (v := _tetrahedral_valence(m)))
    one = F(1)

    if tetrahedral and chalcogens:

        def ortho(m, x, _):
            return _balanced(a, ((*m, one),), ((x, F(4)),))

        def lgps(m, x, z):
            return _balanced(a, ((*m, one),), ((x, F(18, 5)), (z, F(2, 5))))

        def argyrodite(m, x, z):
            return _balanced(a, ((*m, one),), ((x, F(4)), (z, F(2))))

        yield SolutionSpec("ortho", tetrahedral, chalcogens, (), (one, F(4), F(0)), ortho)
        free = chalcogens + (large if a == "Li" else ())
        n = (one, F(18, 5), F(2, 5))
        yield SolutionSpec("lgps", tetrahedral, chalcogens, free, n, lgps)
        if a == "Li":
            n = (one, F(4), F(2))
            yield SolutionSpec("argyrodite", tetrahedral, chalcogens, free, n, argyrodite)

    if "P" in others and chalcogens:
        metals = tuple(
            (m, v)
            for m in others
            if m not in ("P", "As", "Sb", "Bi", "Mo", "W") and (v := _octahedral_valence(m, (3, 4)))
        )
        if metals:

            def nasicon(m, x, _):
                return _balanced(a, ((*m, F(2)), ("P", 5, F(3))), ((x, F(12)),))

            n = (F(2), F(12), F(0))
            yield SolutionSpec("nasicon", metals, chalcogens, (), n, nasicon)

    metals = tuple(
        (m, v)
        for m in others
        if m in ("Y", "In", "Zr", "Hf", "Ti") and (v := _octahedral_valence(m, (3, 4)))
    )
    if metals and halides:

        def halide(m, x, _):
            return _balanced(a, ((*m, one),), ((x, F(6)),))

        yield SolutionSpec("halide", metals, halides, (), (one, F(6), F(0)), halide)


def _fixed(name: str, mobile: tuple[str, int], metals, anion: str, n_anion: int) -> Candidate:
    cations = ((mobile[0], 1, F(mobile[1])), *((m, v, F(n)) for m, v, n in metals))
    m, v, _ = metals[0]
    return Candidate(
        name, cations, ((anion, F(n_anion)),), framework_radius=ELEMENTS[m].ion(v).radius
    )


def candidates(elements: tuple[str, ...]) -> Iterator[Candidate]:
    """Line compounds that contain exactly ``elements`` (canonical order)."""
    a, framework, anions = _split(elements)
    if a is None or not anions:
        return
    if len(anions) != 1:
        if not framework and a == "Li" and len(anions) == 2 and "O" in anions:
            x = next(e for e in anions if e != "O")
            if x in ("Cl", "Br"):
                yield Candidate("antiperovskite", (("Li", 1, F(3)),), (("O", F(1)), (x, F(1))))
        return
    x = anions[0]
    if x not in CHALCOGENS:
        return
    if len(framework) == 1:
        m = framework[0]
        tet = _tetrahedral_valence(m)
        if tet == 5:
            yield _fixed("pyro", (a, 4), [(m, 5, 2)], x, 7)
            yield _fixed("li7p3s11", (a, 7), [(m, 5, 3)], x, 11)
        if m == "P":
            yield _fixed("hypo", (a, 4), [(m, 4, 2)], x, 6)
        if tet == 4:
            yield _fixed("meta", (a, 2), [(m, 4, 1)], x, 3)
        if 3 in ELEMENTS[m].valences and m not in ("B", "La"):
            yield _fixed("layered", (a, 1), [(m, 3, 1)], x, 2)
    if len(framework) == 2 and "P" in framework:
        m = next(e for e in framework if e != "P")
        if m in ("Zn", "Cd", "Mg", "Mn"):
            yield _fixed("divalent", (a, 1), [(m, 2, 1), ("P", 5, 1)], x, 4)
