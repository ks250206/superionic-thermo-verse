"""Structure prototypes: which phases can exist in an exact element set.

A prototype puts ions that fit (valence, coordination) on its sites and fixes
the mobile-ion content by charge balance. This module decides stoichiometry and
structural descriptors only; energies and conductivities belong to a world.
"""

from __future__ import annotations

import math
from collections.abc import Iterator
from dataclasses import dataclass
from fractions import Fraction as F

from .composition import Composition
from .elements import CHALCOGENS, ELEMENTS, HALIDES

K_B = 8.617333262e-5  # eV/K

# Discrete mixing fractions stand in for continuous solid solutions until M4.
_MIX2 = (F(1, 4), F(1, 3), F(1, 2), F(2, 3), F(3, 4))
_MIX3 = tuple((F(a, 4), F(b, 4), F(4 - a - b, 4)) for a in (1, 2) for b in (1, 2) if a + b < 4)
_CHALCOGEN_MIX = (F(1, 8), F(1, 4), F(1, 2), F(3, 4))


@dataclass(frozen=True)
class Candidate:
    prototype: str
    cations: tuple[tuple[str, int, F], ...]  # (element, valence, amount)
    anions: tuple[tuple[str, F], ...]
    framework_radius: float = 0.0
    # Size mismatch of ions sharing a site (relative standard deviation, 0 = none).
    mismatch: float = 0.0
    # Halide amount per formula unit and how freely it swaps with sulfide (0..1).
    halide: float = 0.0
    antisite: float = 0.0
    # Ideal configurational entropy of shared sites, eV/K per formula unit.
    mixing_entropy: float = 0.0

    @property
    def composition(self) -> Composition:
        amounts: dict[str, F] = {}
        for e, _, n in self.cations:
            amounts[e] = amounts.get(e, F(0)) + n
        for e, n in self.anions:
            amounts[e] = amounts.get(e, F(0)) + n
        return Composition(amounts)

    @property
    def charge(self) -> F:
        return sum((v * n for _, v, n in self.cations), F(0)) + sum(
            (ELEMENTS[e].valences[0] * n for e, n in self.anions), F(0)
        )


Mix = tuple[tuple[str, F], ...]


def _mixes(elements: tuple[str, ...], grid2=_MIX2, grid3=_MIX3) -> list[Mix]:
    """Ways to fill one site with all of ``elements``."""
    if len(elements) == 1:
        return [((elements[0], F(1)),)]
    if len(elements) == 2:
        return [tuple(zip(elements, (x, 1 - x))) for x in grid2]
    if len(elements) == 3:
        return [tuple(zip(elements, w)) for w in grid3]
    return []


def _site_entropy(mix: Mix) -> float:
    return -K_B * sum(float(x) * math.log(x) for _, x in mix)


def _radius_stats(pairs: list[tuple[float, F]]) -> tuple[float, float]:
    mean = sum(r * float(x) for r, x in pairs)
    var = sum(float(x) * (r - mean) ** 2 for r, x in pairs)
    return mean, math.sqrt(var) / mean


def _tetrahedral_valence(element: str) -> int | None:
    vs = [i.valence for i in ELEMENTS[element].ions if i.tetrahedral]
    return vs[0] if vs else None


def _octahedral_valence(element: str, valences: tuple[int, ...]) -> int | None:
    vs = [i.valence for i in ELEMENTS[element].ions if i.octahedral and i.valence in valences]
    return vs[0] if vs else None


def _with_chalcogens(
    amount: F, chalcogens: tuple[str, ...]
) -> list[tuple[tuple[tuple[str, F], ...], float, float]]:
    """Fill ``amount`` chalcogen positions: (anions, entropy, size mismatch)."""
    if len(chalcogens) == 1:
        return [(((chalcogens[0], amount),), 0.0, 0.0)]
    if len(chalcogens) != 2 or "S" not in chalcogens:
        return []
    guest = next(c for c in chalcogens if c != "S")
    out = []
    for y in _CHALCOGEN_MIX:
        mix: Mix = (("S", 1 - y), (guest, y))
        _, mismatch = _radius_stats([(ELEMENTS[a].ions[0].radius, x) for a, x in mix])
        anions = tuple((a, x * amount) for a, x in mix)
        out.append((anions, float(amount) * _site_entropy(mix), mismatch))
    return out


def _tetrahedral_family(
    mobile: str, framework: tuple[str, ...], anions: tuple[str, ...]
) -> Iterator[Candidate]:
    """A_x M S4, its mixed-M (LGPS-type) solutions, and argyrodites A6 M S5 X."""
    valence = {m: _tetrahedral_valence(m) for m in framework}
    if not framework or any(v is None for v in valence.values()):
        return
    halides = tuple(a for a in anions if a in HALIDES)
    chalcogens = tuple(a for a in anions if a in CHALCOGENS)
    if not chalcogens or "F" in halides or len(halides) > 2:
        return
    for mix in _mixes(framework):
        yield from _tetrahedral_phases(mobile, mix, chalcogens, halides)


def _tetrahedral_phases(
    mobile: str, mix: Mix, chalcogens: tuple[str, ...], halides: tuple[str, ...]
) -> Iterator[Candidate]:
    sulfide = ELEMENTS["S"].ions[0].radius
    ions = tuple((m, _tetrahedral_valence(m), x) for m, x in mix)
    v = sum((z * x for _, z, x in ions), F(0))
    # Compare bond lengths, not bare radii: that is what strains the lattice.
    bond, m_mis = _radius_stats([(ELEMENTS[m].ion(z).radius + sulfide, x) for m, z, x in ions])

    def make(name, li, anions, entropy, a_mis, halide=F(0), antisite=0.0):
        return Candidate(
            name,
            ((mobile, 1, li), *ions),
            anions,
            framework_radius=bond - sulfide,
            mismatch=math.hypot(m_mis, a_mis),
            halide=float(halide),
            antisite=antisite,
            mixing_entropy=_site_entropy(mix) + entropy,
        )

    li = 8 - v
    superionic = len(mix) > 1 and 3 < li < 4
    if not halides:
        for ch, s, mis in _with_chalcogens(F(4), chalcogens):
            if li > 0:
                yield make("ortho", li, ch, s, mis)
            if superionic:
                yield make("lgps", li, ch, s, mis)
            if mobile == "Li":
                yield make("argyrodite", 12 - v, _scale(ch), s * 1.5, mis)
        return
    if mobile != "Li":
        return
    for hal in _mixes(halides, (F(1, 2),)):
        rh, h_mis = _radius_stats([(ELEMENTS[a].ions[0].radius, y) for a, y in hal])
        swap = math.exp(-(((rh - sulfide) / 0.2) ** 2))
        for x in (F(1), F(3, 2)):
            # Two free-anion sites per formula unit are shared by S and the halide.
            share: Mix = (("X", x / 2), ("S", 1 - x / 2))
            s_hal = 2 * swap * _site_entropy(share) + float(x) * _site_entropy(hal)
            for ch, s, mis in _with_chalcogens(6 - x, chalcogens):
                anions = ch + tuple((a, x * y) for a, y in hal)
                total_mis = math.hypot(mis, h_mis)
                yield make("argyrodite", 12 - v - x, anions, s + s_hal, total_mis, x, swap)
        if superionic:
            x = F(1, 10)
            s_hal = 4 * swap * _site_entropy((("X", x / 4), ("S", 1 - x / 4)))
            for ch, s, mis in _with_chalcogens(4 - x, chalcogens):
                anions = ch + tuple((a, x * y) for a, y in hal)
                yield make("lgps", li - x, anions, s + s_hal, mis, x, swap)


def _scale(chalcogens: tuple[tuple[str, F], ...]) -> tuple[tuple[str, F], ...]:
    """S4 filling rescaled to the six chalcogens of A7PS6."""
    return tuple((a, n * F(3, 2)) for a, n in chalcogens)


def _fixed(
    name: str, mobile: tuple[str, int] | None, metals, anion: str, n_anion: int
) -> Candidate:
    cations = tuple((m, v, F(n)) for m, v, n in metals)
    if mobile:
        cations = ((mobile[0], 1, F(mobile[1])), *cations)
    m, v, _ = metals[0]
    return Candidate(
        name, cations, ((anion, F(n_anion)),), framework_radius=ELEMENTS[m].ion(v).radius
    )


def candidates(elements: tuple[str, ...]) -> Iterator[Candidate]:
    """Prototype phases that contain exactly ``elements`` (canonical order)."""
    cations = tuple(e for e in elements if not ELEMENTS[e].is_anion)
    anions = tuple(e for e in elements if ELEMENTS[e].is_anion)
    mobiles = [m for m in ("Li", "Na") if m in cations]
    if len(mobiles) != 1 or not anions:
        return
    a = mobiles[0]
    framework = tuple(c for c in cations if c != a)
    yield from _tetrahedral_family(a, framework, anions)

    if len(anions) != 1:
        if not framework and a == "Li" and len(anions) == 2 and "O" in anions:
            x = next(e for e in anions if e != "O")
            if x in ("Cl", "Br"):
                yield Candidate("antiperovskite", (("Li", 1, F(3)),), (("O", F(1)), (x, F(1))))
        return
    x = anions[0]
    if x in CHALCOGENS and len(framework) == 1:
        m = framework[0]
        valences = ELEMENTS[m].valences
        tet = _tetrahedral_valence(m)
        if tet == 5:
            yield _fixed("pyro", (a, 4), [(m, 5, 2)], x, 7)
            yield _fixed("li7p3s11", (a, 7), [(m, 5, 3)], x, 11)
        if m == "P":
            yield _fixed("hypo", (a, 4), [(m, 4, 2)], x, 6)
        if tet == 4:
            yield _fixed("meta", (a, 2), [(m, 4, 1)], x, 3)
        if 3 in valences and m not in ("B", "La"):
            yield _fixed("layered", (a, 1), [(m, 3, 1)], x, 2)
    if x in CHALCOGENS and len(framework) == 2 and "P" in framework:
        m = next(e for e in framework if e != "P")
        if 4 in ELEMENTS[m].valences and _octahedral_valence(m, (4,)) and m not in ("Mo", "W"):
            yield _fixed("nasicon", (a, 1), [(m, 4, 2), ("P", 5, 3)], x, 12)
        if m in ("Zn", "Cd", "Mg", "Mn"):
            yield _fixed("divalent", (a, 1), [(m, 2, 1), ("P", 5, 1)], x, 4)
    if x in HALIDES and len(framework) == 1:
        m = framework[0]
        v = _octahedral_valence(m, (3, 4))
        if v and m in ("Y", "In", "Zr", "Hf", "Ti"):
            yield _fixed("halide", (a, 6 - v), [(m, v, 1)], x, 6)
