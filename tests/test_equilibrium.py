import itertools

import numpy as np
import pytest
from scipy.optimize import linprog

from superionic_thermo_verse.composition import Composition
from superionic_thermo_verse.elements import ANIONS, CATIONS
from superionic_thermo_verse.equilibrium import ROUTES, System, energy_above_hull, solve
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
        eq = solve(world, c, float(rng.uniform(300, 1200)), ROUTES[int(rng.integers(2))])
        assert len(eq.phases) <= len(c.elements)
        assert sum(p.atomic for p in eq.phases) == pytest.approx(1)
        assert sum(p.volume for p in eq.phases) == pytest.approx(1)
        for e in c.elements:
            total = sum(p.atomic * p.phase.composition.fraction(e) for p in eq.phases)
            assert total == pytest.approx(c.fraction(e), abs=1e-7)
        assert abs(eq.gap) <= 1e-6


@pytest.mark.parametrize("route", ROUTES)
@pytest.mark.parametrize("kind", ["anchored", "counterfactual"])
@pytest.mark.parametrize("elements", [("Li", "Ge", "P", "S", "Cl"), ("Li", "Sb", "Zr", "S", "O")])
def test_no_phase_lies_below_the_solution(elements, kind, route):
    """Independent of the solver's own search: sample the solution phases densely."""
    rng = np.random.default_rng(7)
    world = World.create(kind, 2)
    for t in (400.0, 750.0, 1100.0):
        c = Composition({e: int(rng.integers(1, 12)) for e in elements})
        eq = solve(world, c, t, route)
        mu = np.array([eq.chemical_potentials[e] for e in elements])

        def allowed(kind, els, t=t):
            return route == "solid_state" or t >= world.crystallisation(kind, els)

        for p in world.phases(elements):
            if allowed(p.kind, p.composition.elements):
                x = np.array([p.composition.fraction(e) for e in elements])
                assert p.gibbs(t) - x @ mu > -1e-6, p.id
        for s in world.solutions(elements):
            if not allowed(s.kind, s.elements):
                continue
            for spread in (0.1, 0.5, 2.0):
                y = tuple(rng.dirichlet(np.full(n, spread), 20000) for n in s.shape)
                n = s.composition(y)
                at = [elements.index(e) for e in s.elements]
                excess = (s.gibbs(y, t) - n @ mu[at]) / n.sum(axis=1)
                assert excess.min() > -1e-6, s.kind


@pytest.mark.parametrize("formula", ["Li5PS5", "Li5P2S6", "LiPS3", "Li7PS9", "Li2P3S"])
def test_matches_a_dense_grid_in_a_ternary(formula):
    """Independent check: a linear programme over a fine grid of solution compositions."""
    world, t = World.create("anchored", 2), 1000.0
    c = Composition.parse(formula)
    x = np.array([c.fraction(e) for e in c.elements])
    a = [[p.composition.fraction(e) for e in c.elements] for p in world.phases(c.elements)]
    g = [p.gibbs(t) for p in world.phases(c.elements)]
    for s in world.solutions(c.elements):
        y = tuple(np.ones((1, 1)) if n == 1 else simplex_grid(n, 60) for n in s.shape)
        counts = [len(v) for v in y]
        index = np.indices(counts).reshape(3, -1)
        full = tuple(v[i] for v, i in zip(y, index))
        n = s.composition(full)
        a += list(n / n.sum(axis=1, keepdims=True))
        g += list(s.gibbs(full, t) / n.sum(axis=1))
    best = linprog(g, A_eq=np.array(a).T, b_eq=x, method="highs").fun
    found = solve(world, c, t).gibbs
    assert best - 2e-4 < found < best + 1e-6


def simplex_grid(n, steps):
    points = [p for p in itertools.product(range(steps + 1), repeat=n - 1) if sum(p) <= steps]
    return np.array([(*p, steps - sum(p)) for p in points]) / steps


def series(eq, trace=2e-3):
    return [p.phase.series for p in eq.phases if p.atomic > trace]


@pytest.mark.parametrize(
    ("formula", "kind"),
    [("Li10GeP2S12", "lgps"), ("Li6PS5Cl", "argyrodite"), ("Li5.5PS4.5Cl1.5", "argyrodite"),
     ("Li3PS4", "ortho")],
)  # fmt: skip
def test_known_electrolytes_form_single_phase(formula, kind):
    for seed in range(5):
        eq = solve(World.create("anchored", seed), Composition.parse(formula), 800)
        assert series(eq) == [kind], seed


def test_solid_solution_is_continuous():
    """No spurious two-phase fields between arbitrary mixing ratios."""
    world = World.create("anchored", 0)
    previous = None
    for ge in np.linspace(0.85, 1.25, 17):
        c = Composition.parse(f"Li{9 + ge:.4f}Ge{ge:.4f}P{3 - ge:.4f}S12")
        eq = solve(world, c, 800)
        assert series(eq) == ["lgps"], ge
        value = eq.log_sigma(world.params.mixing_penalty)
        assert previous is None or abs(value - previous) < 0.15
        previous = value


def test_li7p3s11_needs_a_glass_and_mild_heating():
    formed = 0
    c = Composition.parse("Li7P3S11")
    for seed in range(5):
        world = World.create("anchored", seed)
        for t in (300, 600, 850):
            assert "li7p3s11:Li7P3S11" not in series(solve(world, c, t), 0), (seed, t)
        formed += series(solve(world, c, 540, "milling"))[0] == "li7p3s11:Li7P3S11"
        assert series(solve(world, c, 400, "milling"))[0] == "liquid"
    assert formed >= 4


def test_strong_heating_of_a_glass_ends_in_equilibrium():
    world = World.create("anchored", 0)
    c = Composition.parse("Li10GeP2S12")
    milled, plain = solve(world, c, 850, "milling"), solve(world, c, 850)
    assert milled.gibbs == pytest.approx(plain.gibbs, abs=1e-6)


def test_everything_melts_in_the_end():
    eq = solve(World.create("anchored", 0), Composition.parse("Li3PS4"), 1400)
    assert series(eq)[0] == "liquid"
    assert eq.phases[0].atomic > 0.95


def test_a_reused_system_agrees_with_fresh_ones():
    world = World.create("anchored", 0)
    elements = ("Li", "Ge", "P", "S", "Cl")
    shared, rng = System(world, elements, 800), np.random.default_rng(3)
    for _ in range(25):
        c = Composition({e: int(rng.integers(1, 20)) for e in elements})
        a, b = shared.solve(c), solve(world, c, 800)
        assert a.gibbs == pytest.approx(b.gibbs, abs=1e-6)
        assert set(series(a, 0.02)) <= set(series(b, 0))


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
    assert series(hot) == ["argyrodite"]
    assert hot.log_sigma(0.5) > cold.log_sigma(0.5)


def test_stable_phase_is_on_the_hull_and_others_are_above():
    world = World.create("anchored", 0)
    c = Composition.parse("Li3PS4")
    stable = {p.phase.id for p in solve(world, c).phases}
    for p in world.phases(c.elements):
        e = energy_above_hull(world, p)
        assert e >= 0
        if p.id in stable:
            assert e < 1e-6


def test_temperature_must_be_positive():
    with pytest.raises(ValueError):
        solve(World.create("anchored", 0), Composition.parse("Li2S"), 0)


def test_unknown_route_is_refused():
    with pytest.raises(ValueError, match="route"):
        solve(World.create("anchored", 0), Composition.parse("Li2S"), 500, "magic")
