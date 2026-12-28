"""Element table: allowed valences, electronegativity and ionic radii.

To add an element, add one entry to ``_CATIONS`` or ``_ANIONS``; everything else
(charge balance, phase generation, CLI) is driven by this table.
Electronegativities are Pauling values. Radii are Shannon-type ionic radii in
angstrom, rounded, for the coordination typical of sulfides.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Ion:
    valence: int
    radius: float
    tetrahedral: bool = False
    octahedral: bool = False
    # Energy (eV per ion) of reaching a valence that sulfides rarely support.
    cost: float = 0.0


@dataclass(frozen=True)
class Element:
    symbol: str
    electronegativity: float
    ions: tuple[Ion, ...]

    @property
    def valences(self) -> tuple[int, ...]:
        return tuple(i.valence for i in self.ions)

    def ion(self, valence: int) -> Ion:
        return next(i for i in self.ions if i.valence == valence)

    @property
    def is_anion(self) -> bool:
        return self.ions[0].valence < 0


def _t(valence: int, radius: float, cost: float = 0.0) -> Ion:
    return Ion(valence, radius, tetrahedral=True, cost=cost)


def _o(valence: int, radius: float, cost: float = 0.0) -> Ion:
    return Ion(valence, radius, octahedral=True, cost=cost)


def _to(valence: int, radius: float, cost: float = 0.0) -> Ion:
    return Ion(valence, radius, tetrahedral=True, octahedral=True, cost=cost)


_CATIONS = {
    "Li": (0.98, (Ion(1, 0.76),)),
    "Na": (0.93, (Ion(1, 1.02),)),
    "Mg": (1.31, (_o(2, 0.72),)),
    "Ca": (1.00, (Ion(2, 1.00),)),
    "Sr": (0.95, (Ion(2, 1.18),)),
    "Ba": (0.89, (Ion(2, 1.35),)),
    "Zn": (1.65, (_t(2, 0.60),)),
    "Cd": (1.69, (_t(2, 0.78),)),
    "Mn": (1.55, (_to(2, 0.66),)),
    "B": (2.04, (_t(3, 0.11),)),
    "Al": (1.61, (_t(3, 0.39),)),
    "Ga": (1.81, (_t(3, 0.47),)),
    "In": (1.78, (_to(3, 0.62),)),
    "Y": (1.22, (_o(3, 0.90),)),
    "La": (1.10, (Ion(3, 1.03),)),
    "Bi": (2.02, (_o(3, 1.03),)),
    "Si": (1.90, (_t(4, 0.26),)),
    "Ge": (2.01, (Ion(2, 0.73), _t(4, 0.39))),
    "Sn": (1.96, (Ion(2, 1.18), _to(4, 0.55))),
    "Ti": (1.54, (_o(4, 0.61),)),
    "Zr": (1.33, (_o(4, 0.72),)),
    "Hf": (1.30, (_o(4, 0.71),)),
    # P(4) is the formal valence of the P-P bonded P2S6(4-) unit.
    "P": (2.19, (Ion(4, 0.30, cost=0.25), _t(5, 0.17))),
    "As": (2.18, (_o(3, 0.58), _t(5, 0.34, 0.30))),
    "Sb": (2.05, (_o(3, 0.76), _t(5, 0.60, 0.70))),
    "V": (1.63, (_t(5, 0.36),)),
    "Nb": (1.60, (_t(5, 0.48),)),
    "Ta": (1.50, (_t(5, 0.50),)),
    "Mo": (2.16, (_o(4, 0.65), _t(6, 0.41, 0.50))),
    "W": (2.36, (_o(4, 0.66), _t(6, 0.42, 0.30))),
}
_ANIONS = {
    "S": (2.58, (Ion(-2, 1.84),)),
    "O": (3.44, (Ion(-2, 1.40),)),
    "Se": (2.55, (Ion(-2, 1.98),)),
    "F": (3.98, (Ion(-1, 1.33),)),
    "Cl": (3.16, (Ion(-1, 1.81),)),
    "Br": (2.96, (Ion(-1, 1.96),)),
    "I": (2.66, (Ion(-1, 2.20),)),
}

ELEMENTS: dict[str, Element] = {
    s: Element(s, en, ions) for s, (en, ions) in {**_CATIONS, **_ANIONS}.items()
}
CATIONS: tuple[str, ...] = tuple(_CATIONS)
ANIONS: tuple[str, ...] = tuple(_ANIONS)
HALIDES: tuple[str, ...] = ("F", "Cl", "Br", "I")
CHALCOGENS: tuple[str, ...] = ("S", "O", "Se")

# Li first, then cations and anions, each by increasing electronegativity:
# gives the customary order (Li10GeP2S12, Li6PS5Cl).
_ORDER = {s: (s != "Li", e.is_anion, e.electronegativity, s) for s, e in ELEMENTS.items()}


def ordered(symbols) -> tuple[str, ...]:
    """Unique symbols in canonical order."""
    return tuple(sorted(set(symbols), key=_ORDER.__getitem__))
