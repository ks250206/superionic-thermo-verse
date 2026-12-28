import itertools

import pytest

from superionic_thermo_verse.composition import Composition, valence_assignments
from superionic_thermo_verse.elements import ANIONS, CATIONS
from superionic_thermo_verse.equilibrium import energy_above_hull
from superionic_thermo_verse.prototypes import candidates
from superionic_thermo_verse.world import World, reference_energy

WIDE = ("Li", "Sn", "Ge", "P", "S", "O", "Cl")


def table(world, elements):
    return {p.id: p for p in world.phases(elements)}


@pytest.mark.parametrize("kind", ["anchored", "counterfactual"])
def test_phase_does_not_depend_on_parent_system(kind):
    small = table(World.create(kind, 3), ("Li", "P", "S"))
    large = table(World.create(kind, 3), WIDE)
    assert small.items() <= large.items()


def test_generation_order_does_not_matter():
    a, b = World.create("anchored", 5), World.create("anchored", 5)
    a.phases(("Li", "Ge", "S"))
    assert table(a, WIDE) == table(b, reversed(WIDE))


def test_seeds_and_kinds_differ():
    worlds = [World.create("anchored", 0), World.create("anchored", 1)]
    worlds.append(World.create("counterfactual", 0))
    seen = {table(w, ("Li", "P", "S"))["ortho:Li3PS4"].enthalpy for w in worlds}
    assert len(seen) == 3


def test_ids_are_unique():
    phases = World.create("anchored", 0).phases(WIDE)
    assert len({p.id for p in phases}) == len(phases)


def test_every_prototype_is_exactly_neutral_and_uses_all_elements():
    checked = set()
    for others in itertools.combinations([c for c in CATIONS if c != "Li"], 2):
        for anions in [("S",), ("S", "Cl"), ("S", "O")]:
            for metals in [others[:1], others]:
                els = Composition({e: 1 for e in ("Li", *metals, *anions)}).elements
                for c in candidates(els):
                    assert c.charge == 0, c
                    assert c.composition.elements == els
                    checked.add(c.prototype)
    assert {"ortho", "lgps", "argyrodite", "nasicon", "meta"} <= checked


def test_all_phases_have_realistic_valences():
    for p in World.create("anchored", 0).phases(WIDE):
        if p.kind != "element":
            assert valence_assignments(p.composition), p.id


def test_mixed_anion_reference_pairs_the_best_bonds():
    # Li6PS5Cl must be referred to LiCl + Li2S + P2S5, not to an average anion.
    mixed = reference_energy((("Li", 1, 6), ("P", 5, 1)), (("S", 5), ("Cl", 1)))
    parts = [
        reference_energy((("Li", 1, 1),), (("Cl", 1),)),
        reference_energy((("Li", 1, 5), ("P", 5, 1)), (("S", 5),)),
    ]
    assert mixed == pytest.approx(sum(parts))


def test_bond_assignment_agrees_between_two_and_three_anions():
    cations = (("Li", 1, 6), ("P", 5, 1))
    two = reference_energy(cations, (("S", 5), ("Cl", 1)))
    three = reference_energy(cations, (("S", 2), ("S", 3), ("Cl", 1)))
    assert three == pytest.approx(two)


# Rounded textbook standard enthalpies, kJ/mol. Only the scale is checked:
# worlds are synthetic and are not calibrated yet.
@pytest.mark.parametrize(
    ("formula", "kj_per_mol"),
    [
        ("Li2S", -441), ("Li2O", -598), ("LiF", -616), ("LiCl", -409), ("LiBr", -351),
        ("LiI", -270), ("MgS", -346), ("CaS", -482), ("ZnS", -206), ("Al2S3", -724),
        ("La2S3", -1209), ("ZnO", -350), ("SiO2", -911), ("Al2O3", -1676),
    ],
)  # fmt: skip
def test_binary_enthalpies_have_realistic_scale(formula, kj_per_mol):
    c = Composition.parse(formula)
    world = World.create("anchored", 0)
    p = next(p for p in world.exact_phases(c.elements) if p.composition == c)
    assert p.enthalpy == pytest.approx(kj_per_mol / 96.485 / float(c.atoms), rel=0.3)


@pytest.mark.parametrize("seed", range(5))
def test_anchored_world_ranks_known_electrolytes(seed):
    world = World.create("anchored", seed)
    phases = table(world, ("Li", "Ge", "P", "S", "Cl", "I"))
    s = {k: phases[k].log_sigma for k in phases}
    assert s["lgps:Li10GeP2S12"] > s["argyrodite:Li6PS5Cl"] > s["ortho:Li3PS4"]
    assert s["argyrodite:Li11P2S9Cl3"] > s["argyrodite:Li6PS5Cl"]
    assert s["argyrodite:Li6PS5Cl"] > s["argyrodite:Li6PS5I"] + 1
    # A good glass-ceramic conductor that equilibrium alone never yields.
    assert energy_above_hull(world, phases["li7p3s11:Li7P3S11"], 800) > 0


def test_counterfactual_worlds_change_the_winner():
    names = ("lgps:Li10GeP2S12", "argyrodite:Li6PS5Cl", "ortho:Li3PS4", "ortho:Li4GeS4")
    winners = set()
    for seed in range(20):
        t = table(World.create("counterfactual", seed), ("Li", "Ge", "P", "S", "Cl"))
        winners.add(max(names, key=lambda n: t[n].log_sigma))
    assert len(winners) >= 3


@pytest.mark.parametrize(
    ("kind", "phase", "expected"),
    [
        ("anchored", "lgps:Li10GeP2S12", (-1.1881432, 0.0185821, -2.1588072)),
        ("counterfactual", "argyrodite:Li6PS5Cl", (-1.3851979, 0.0270578, -11.6514252)),
    ],
)
def test_world_is_pinned(kind, phase, expected):
    """Fails when any change (code or numpy) alters worlds: bump WORLD_VERSION."""
    p = table(World.create(kind, 0), ("Li", "Ge", "P", "S", "Cl"))[phase]
    assert (p.enthalpy, p.entropy * 1e3, p.log_sigma) == pytest.approx(expected, abs=1e-6)


def test_unsupported_mixtures_have_no_compounds():
    world = World.create("anchored", 0)
    assert world.exact_phases(("Li", "Ge")) == ()
    assert world.exact_phases(ANIONS[:2]) == ()
