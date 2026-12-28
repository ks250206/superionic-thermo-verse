from fractions import Fraction

import pytest

from superionic_thermo_verse.composition import (
    Composition,
    CompositionError,
    valence_assignments,
)


@pytest.mark.parametrize(
    ("text", "formula"),
    [
        ("Li10GeP2S12", "Li10GeP2S12"),
        ("S12P2GeLi10", "Li10GeP2S12"),
        ("Li5.5PS4.5Cl1.5", "Li11P2S9Cl3"),
        ("Li2Li2SS", "Li2S"),
        ("Li 6 P S5 Cl", "Li6PS5Cl"),
    ],
)
def test_formula_is_canonical(text, formula):
    assert Composition.parse(text).formula == formula


@pytest.mark.parametrize("text", ["", "li2s", "Fe2S3", "Li2(S)", "Li-2S", "Li0"])
def test_bad_formula_is_rejected(text):
    with pytest.raises(CompositionError):
        Composition.parse(text)


def test_amounts_are_exact():
    c = Composition.parse("Li0.1S0.05")
    assert c.amounts == {"Li": Fraction(1, 10), "S": Fraction(1, 20)}


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Li3PS4", [{"Li": 1, "P": 5, "S": -2}]),
        ("Li4P2S6", [{"Li": 1, "P": 4, "S": -2}]),
        ("SnS", [{"Sn": 2, "S": -2}]),
        ("SnS2", [{"Sn": 4, "S": -2}]),
        ("Li3PS5", []),
        ("LiP", []),
    ],
)
def test_valences(text, expected):
    assert valence_assignments(Composition.parse(text)) == expected


def test_rounded_literature_formula_is_neutral():
    assert valence_assignments(Composition.parse("Li9.54Si1.74P1.44S11.7Cl0.3"))
