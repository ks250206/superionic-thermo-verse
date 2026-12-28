import numpy as np
import pytest

from superionic_thermo_verse.composition import Composition, CompositionError
from superionic_thermo_verse.equilibrium import solve
from superionic_thermo_verse.section import Plane, compute_section, suggest_members
from superionic_thermo_verse.world import World

C = Composition.parse
SECTIONS = [
    (("Li2S", "P2S5", "GeS2"), 800),
    (("Li2S", "P2S5", "LiCl"), 300),
    (("Li", "P", "S"), 800),
    (("Li2S", "SiP2S7", "LiCl"), 900),
]


@pytest.mark.parametrize("kind", ["anchored", "counterfactual"])
@pytest.mark.parametrize(("members", "t"), SECTIONS)
def test_regions_tile_the_triangle_and_match_point_solves(kind, members, t):
    world = World.create(kind, 1)
    section = compute_section(world, [C(m) for m in members], t)
    assert section.coverage == pytest.approx(1, abs=1e-6)
    plane = Plane(section.members)
    rng = np.random.default_rng(0)
    for region in section.regions:
        # A random interior point of each polygon must give the same phases.
        w = rng.dirichlet(np.ones(len(region.polygon))) @ region.polygon
        eq = solve(world, plane.composition(w), t)
        assert {p.phase.id for p in eq.phases} <= {p.id for p in region.phases}


def test_locate():
    plane = Plane([C("Li2S"), C("P2S5"), C("LiCl")])
    assert plane.locate(C("Li6PS5Cl")) == pytest.approx([0.625, 0.125, 0.25])
    assert plane.locate(C("Li3PS4")) == pytest.approx([0.75, 0.25, 0])
    assert plane.locate(C("Li4GeS4")) is None  # other element
    assert plane.locate(C("LiPS6")) is None  # off the plane
    assert plane.locate(C("Li3Cl4PS2")) is None


@pytest.mark.parametrize("members", [("Li2S", "P2S5"), ("Li2S", "Li4S2", "P2S5")])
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


def test_no_suggestion_without_a_framework():
    assert suggest_members(C("Li2S")) is None
