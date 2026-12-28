import numpy as np
import pytest

from superionic_thermo_verse.composition import Composition, CompositionError
from superionic_thermo_verse.equilibrium import solve
from superionic_thermo_verse.section import (
    Plane,
    suggest_members,
    suggest_path,
    temperature_section,
    ternary_section,
)
from superionic_thermo_verse.world import World

C = Composition.parse


def area(outline):
    x, y = outline.T
    return float(x @ np.roll(y, -1) - y @ np.roll(x, -1)) / 2


def inside(point, outlines):
    """Even-odd rule."""
    hit = False
    for o in outlines:
        for (x0, y0), (x1, y1) in zip(o, np.roll(o, -1, axis=0)):
            if (y0 > point[1]) != (y1 > point[1]):
                hit ^= point[0] < x0 + (point[1] - y0) / (y1 - y0) * (x1 - x0)
    return hit


def check_regions(section, size, sample, truth):
    """Regions tile the section, and random points fall into the right one."""
    total = sum(abs(sum(area(o) for o in r.outline)) for r in section.regions)
    assert total == pytest.approx(size, rel=1e-3)
    right = 0
    for p in sample:
        owners = [r.phases for r in section.regions if inside(p, r.outline)]
        assert len(owners) <= 1
        right += owners == [truth(p)]
    # Points next to a boundary may fall on its other side.
    assert right >= 0.93 * len(sample)


def label(eq):
    return tuple(sorted({p.phase.series for p in eq.phases if p.atomic > 2e-4}))


@pytest.mark.parametrize(
    ("kind", "members", "t", "method"),
    [
        ("anchored", ("Li2S", "P2S5", "GeS2"), 800, "solid_state"),
        ("anchored", ("Li2S", "P2S5", "LiCl"), 550, "milling"),
        ("counterfactual", ("Li2S", "P2S5", "LiCl"), 1000, "solid_state"),
        ("counterfactual", ("Li", "P", "S"), 700, "solid_state"),
    ],
)
def test_ternary_regions_match_point_solves(kind, members, t, method):
    world = World.create(kind, 1)
    section = ternary_section(world, [C(m) for m in members], t, method, 20)
    plane = Plane(section.members)
    sample = np.random.default_rng(0).dirichlet(np.ones(3), 60)[:, 1:]

    def truth(p):
        w = np.array([1 - p.sum(), *p])
        return label(solve(world, plane.composition(w), t, method))

    check_regions(section, 0.5, sample, truth)


def test_temperature_regions_match_point_solves():
    world = World.create("anchored", 1)
    section = temperature_section(
        world, [C("Li3PS4"), C("Li4GeS4")], 300, 1300, columns=16, rows=16
    )
    plane = Plane(section.members)
    rng = np.random.default_rng(0)
    sample = np.column_stack([rng.uniform(0, 1, 60), rng.uniform(300, 1300, 60)])

    def truth(p):
        return label(solve(world, plane.composition(np.array([1 - p[0], p[0]])), p[1]))

    check_regions(section, 1000, sample, truth)
    assert ("lgps",) in {r.phases for r in section.regions}
    assert any("liquid" in r.phases for r in section.regions)


def test_ternary_section_and_temperature_section_agree():
    """The bottom edge of the triangle is the isotherm of the pseudo-binary."""
    world = World.create("anchored", 0)
    ternary = ternary_section(world, [C("Li2S"), C("P2S5"), C("GeS2")], 800, divisions=16)
    binary = temperature_section(world, [C("Li2S"), C("P2S5")], 700, 900, columns=16, rows=8)
    same = 0
    for x in np.linspace(0.03, 0.97, 40):
        a = [r.phases for r in ternary.regions if inside((x, 1e-6), r.outline)]
        b = [r.phases for r in binary.regions if inside((x, 800.01), r.outline)]
        same += a == b
    assert same >= 36


def test_wrong_number_of_members_is_refused():
    world = World.create("anchored", 0)
    with pytest.raises(CompositionError):
        ternary_section(world, [C("Li2S"), C("P2S5")], 800)
    with pytest.raises(CompositionError):
        temperature_section(world, [C("Li2S")], 300, 900)
    with pytest.raises(ValueError):
        temperature_section(world, [C("Li2S"), C("P2S5")], 900, 300)


def test_locate():
    plane = Plane([C("Li2S"), C("P2S5"), C("LiCl")])
    assert plane.locate(C("Li6PS5Cl")) == pytest.approx([0.625, 0.125, 0.25])
    assert plane.locate(C("Li3PS4")) == pytest.approx([0.75, 0.25, 0])
    assert plane.locate(C("Li4GeS4")) is None  # other element
    assert plane.locate(C("LiPS6")) is None  # off the plane
    assert plane.locate(C("Li3Cl4PS2")) is None


@pytest.mark.parametrize("members", [("Li2S", "Li4S2"), ("Li2S", "Li4S2", "P2S5")])
def test_dependent_members_are_rejected(members):
    with pytest.raises(CompositionError):
        Plane([C(m) for m in members])


@pytest.mark.parametrize(
    "formula",
    ["Li3PS4", "Li4P2S6", "Li10GeP2S12", "Li6PS5Cl", "Li9.54Si1.74P1.44S11.7Cl0.3",
     "Li6PS4.5O0.5Cl", "Li10SnSiP2S14", "Li5.5PS4.5Cl0.75Br0.75"],
)  # fmt: skip
def test_suggested_section_contains_the_composition(formula):
    members = suggest_members(C(formula))
    w = Plane(members).locate(C(formula))
    assert w is not None
    assert w.sum() == pytest.approx(1)
    path = suggest_path(C(formula))
    assert path[0] == C("Li2S")
    assert Plane(path).locate(C(formula)) is not None


def test_no_suggestion_without_a_framework():
    assert suggest_members(C("Li2S")) is None
    assert suggest_path(C("Li2S")) is None
