"""Exact compositions, formula parsing and charge balance."""

from __future__ import annotations

import itertools
import math
import re
from collections.abc import Mapping
from fractions import Fraction

from .elements import ELEMENTS, ordered

_TOKEN = re.compile(r"([A-Z][a-z]?)(\d+(?:\.\d+)?|\.\d+)?")


class CompositionError(ValueError):
    """The formula cannot be read or uses an unsupported element."""


class Composition:
    """Element amounts as exact fractions, in canonical element order."""

    __slots__ = ("_fractions", "amounts", "elements")

    def __init__(self, amounts: Mapping[str, Fraction | int]):
        unknown = [e for e in amounts if e not in ELEMENTS]
        if unknown:
            raise CompositionError(f"unsupported element: {', '.join(sorted(unknown))}")
        if any(n < 0 for n in amounts.values()):
            raise CompositionError("negative amount")
        present = [e for e, n in amounts.items() if n > 0]
        if not present:
            raise CompositionError("empty composition")
        self.elements: tuple[str, ...] = ordered(present)
        self.amounts: dict[str, Fraction] = {e: Fraction(amounts[e]) for e in self.elements}
        self._fractions: dict[str, float] = {}

    @classmethod
    def parse(cls, formula: str) -> Composition:
        """Read a flat formula such as ``Li5.5PS4.5Cl1.5`` (no parentheses)."""
        text = formula.replace(" ", "")
        amounts: dict[str, Fraction] = {}
        position = 0
        while position < len(text):
            m = _TOKEN.match(text, position)
            if not m:
                raise CompositionError(f"cannot read {formula!r} at {text[position:]!r}")
            symbol, count = m.groups()
            amounts[symbol] = amounts.get(symbol, Fraction(0)) + Fraction(count or 1)
            position = m.end()
        return cls(amounts)

    @property
    def atoms(self) -> Fraction:
        return sum(self.amounts.values(), Fraction(0))

    def fraction(self, element: str) -> float:
        if not self._fractions:
            atoms = self.atoms
            self._fractions.update({e: float(n / atoms) for e, n in self.amounts.items()})
        return self._fractions.get(element, 0.0)

    @property
    def formula(self) -> str:
        """Reduced integer formula; equal for proportional compositions."""
        scale = math.lcm(*(n.denominator for n in self.amounts.values()))
        counts = {e: int(n * scale) for e, n in self.amounts.items()}
        divisor = math.gcd(*counts.values())
        return "".join(e + (str(n // divisor) if n != divisor else "") for e, n in counts.items())

    def __eq__(self, other: object) -> bool:
        return isinstance(other, Composition) and self.formula == other.formula

    def __hash__(self) -> int:
        return hash(self.formula)

    def __repr__(self) -> str:
        return f"Composition({self.formula})"


def valence_assignments(composition: Composition, tolerance: float = 1e-3) -> list[dict[str, int]]:
    """All charge-neutral assignments with one valence per element.

    ``tolerance`` is the allowed imbalance relative to the anion charge, so that
    rounded formulas from the literature (Li9.54Si1.74P1.44S11.7Cl0.3) pass.
    """
    elements = composition.elements
    out = []
    for choice in itertools.product(*(ELEMENTS[e].valences for e in elements)):
        charge = sum(v * composition.amounts[e] for v, e in zip(choice, elements))
        negative = -sum(v * composition.amounts[e] for v, e in zip(choice, elements) if v < 0)
        if negative > 0 and abs(charge) <= Fraction(tolerance) * negative:
            out.append(dict(zip(elements, choice)))
    return out
