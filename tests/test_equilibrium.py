import itertools

import numpy as np
import pytest

from superionic_thermo_verse.composition import Composition
from superionic_thermo_verse.elements import ANIONS, CATIONS
from superionic_thermo_verse.equilibrium import energy_above_hull, solve
from superionic_thermo_verse.world import World


def random_composition(rng, n_cations, n_anions):
    cations = ["Li", *rng.choice([c for c in CATIONS if c != "Li"], n_cations, replace=False)]
    anions = ["S", *rng.choice([a for a in ANIONS if a != "S"], n_anions, replace=False)]
    return Composition({str(e): int(rng.integers(1, 12)) for e in cations + anions})


@pytest.mark.parametrize("sizes", [(1, 0), (2, 0), (2, 1), (3, 1)])
@pytest.mark.parametrize("kind", ["anchored", "counterfactual"])
def test_random_compositions_are_verified(sizes, kind):
    """Includes charge-unbalanced ones: elements absorb any excess."""
    rng = np.random.default_rng(sum(sizes))
    world = World.create(kind, 1)
    for _ in range(25):
        c = random_composition(rng, *sizes)
        eq = solve(world, c, float(rng.uniform(300, 1200)))
        assert len(eq.phases) <= len(c.elements)
        assert sum(p.atomic for p in eq.phases) == pytest.approx(1)
        assert sum(p.volume for p in eq.phases) == pytest.approx(1)
        for e in c.elements:
            total = sum(p.atomic * p.phase.composition.fraction(e) for p in eq.phases)
            assert total == pytest.approx(c.fraction(e), abs=1e-7)
        mu = sum(eq.chemical_potentials[e] * c.fraction(e) for e in c.elements)
        assert mu == pytest.approx(eq.gibbs, abs=1e-7)


@pytest.mark.parametrize("formula", ["Li3PS4", "Li5P2S6", "LiPS3", "Li7PS9", "Li2P3S"])
def test_matches_exhaustive_enumeration(formula):
    """Independent check: try every triple of phases in a ternary system."""
    world, t = World.create("anchored", 2), 700.0
    c = Composition.parse(formula)
    phases = world.phases(c.elements)
    x = np.array([c.fraction(e) for e in c.elements])
    best = np.inf
    for triple in itertools.combinations(phases, 3):
        a = np.array([[p.composition.fraction(e) for p in triple] for e in c.elements])
        if abs(np.linalg.det(a)) < 1e-12:
            continue
        lam = np.linalg.solve(a, x)
        if lam.min() >= -1e-9:
            best = min(best, float(lam @ [p.gibbs(t) for p in triple]))
    assert solve(world, c, t).gibbs == pytest.approx(best, abs=1e-8)


@pytest.mark.parametrize("formula", ["Li10GeP2S12", "Li6PS5Cl"])
def test_known_electrolytes_form_single_phase(formula):
    for seed in range(5):
        eq = solve(World.create("anchored", seed), Composition.parse(formula), 800)
        assert [p.phase.composition.formula for p in eq.phases] == [formula]


def test_excess_metal_and_sulfur_precipitate():
    world = World.create("anchored", 0)
    kinds = {p.phase.id for p in solve(world, Composition.parse("Li4SnS10")).phases}
    assert "S" in kinds
    kinds = {p.phase.id for p in solve(world, Composition.parse("Li4Sn3S2")).phases}
    assert "Sn" in kinds


def test_synthesis_temperature_changes_the_products():
    world = World.create("anchored", 0)
    c = Composition.parse("Li5.5PS4.5Cl1.5")
    cold, hot = solve(world, c, 300), solve(world, c, 800)
    assert len(cold.phases) > 1
    assert len(hot.phases) == 1
    assert hot.log_sigma(0.5) > cold.log_sigma(0.5)


def test_stable_phase_is_on_the_hull_and_others_are_above():
    world = World.create("anchored", 0)
    c = Composition.parse("Li3PS4")
    stable = {p.phase.id for p in solve(world, c).phases}
    for p in world.phases(c.elements):
        e = energy_above_hull(world, p)
        assert e >= 0
        if p.id in stable:
            assert e < 1e-8


def test_temperature_must_be_positive():
    with pytest.raises(ValueError):
        solve(World.create("anchored", 0), Composition.parse("Li2S"), 0)
