import itertools

import numpy as np
import pytest

from superionic_thermo_verse.composition import Composition, valence_assignments
from superionic_thermo_verse.elements import ANIONS, CATIONS
from superionic_thermo_verse.prototypes import candidates
from superionic_thermo_verse.solutions import row
from superionic_thermo_verse.world import World, reference_energy

WIDE = ("Li", "Sn", "Ge", "P", "S", "O", "Cl")


def table(world, elements):
    """Line compounds and the end members of solid solutions, by id."""
    out = {p.id: p for p in world.phases(elements)}
    for s in world.solutions(elements):
        if s.kind != "liquid":
            for k in range(len(s.vertices[0])):
                p = world.instance(s, row(s.vertices, k))
                out[p.id] = p
    return out


# Site fractions of well-known compositions: framework, then S and halide on the free site.
KNOWN = {
    "Li3PS4": ("ortho", {"P": 1}, {"": 1}),
    "Li10GeP2S12": ("lgps", {"Ge": 1 / 3, "P": 2 / 3}, {"S": 1}),
    "Li6PS5Cl": ("argyrodite", {"P": 1}, {"S": 0.5, "Cl": 0.5}),
    "Li6PS5I": ("argyrodite", {"P": 1}, {"S": 0.5, "I": 0.5}),
}


def known(world, formula):
    kind, framework, free = KNOWN[formula]
    s = next(s for s in world.solutions(Composition.parse(formula).elements) if s.kind == kind)
    y = tuple(
        np.array([[share.get(name, 0) for name in names]])
        for share, names in zip((framework, {"S": 1}, free), s.species)
    )
    p = world.instance(s, y)
    assert p.id == f"{kind}:{formula}"
    return p


@pytest.mark.parametrize("kind", ["anchored", "counterfactual"])
def test_phase_does_not_depend_on_parent_system(kind):
    small = table(World.create(kind, 3), ("Li", "P", "S"))
    large = table(World.create(kind, 3), WIDE)
    assert small.keys() <= large.keys()
    for key, p in small.items():
        q = large[key]
        assert (q.enthalpy, q.entropy, q.log_sigma) == pytest.approx(
            (p.enthalpy, p.entropy, p.log_sigma), abs=1e-12
        )


def test_dilute_solutions_approach_the_smaller_system():
    """Absent species must not matter, also away from the end members."""
    world = World.create("anchored", 4)
    rng = np.random.default_rng(0)
    small = {s.kind: s for s in world.solutions(("Li", "P", "S", "Cl"))}
    large = {s.kind: s for s in world.solutions(("Li", "Ge", "P", "S", "Cl"))}
    for kind, s in small.items():
        y = tuple(rng.dirichlet(np.ones(n), 5) for n in s.shape)
        at = [_embed(s, large[kind], i) for i in range(3)]
        z = tuple(v @ m for v, m in zip(y, at))
        assert large[kind].gibbs(z, 700) == pytest.approx(s.gibbs(y, 700), abs=1e-12)
        assert large[kind].log_sigma(row(z, 0)) == pytest.approx(s.log_sigma(row(y, 0)), abs=1e-9)


def _embed(small, large, site):
    """Matrix that maps species of one site of a solution to the same in a larger one."""
    out = np.zeros((small.shape[site], large.shape[site]))
    for i, a in enumerate(small.species[site]):
        out[i, large.species[site].index(a)] = 1
    return out


def test_generation_order_does_not_matter():
    a, b = World.create("anchored", 5), World.create("anchored", 5)
    a.phases(("Li", "Ge", "S"))
    x, y = table(a, WIDE), table(b, WIDE[::-1])
    assert {k: (p.enthalpy, p.log_sigma) for k, p in x.items()} == {
        k: (p.enthalpy, p.log_sigma) for k, p in y.items()
    }


def test_seeds_and_kinds_differ():
    worlds = [World.create("anchored", 0), World.create("anchored", 1)]
    worlds.append(World.create("counterfactual", 0))
    seen = {known(w, "Li3PS4").enthalpy for w in worlds}
    assert len(seen) == 3


def test_ids_are_unique():
    phases = World.create("anchored", 0).phases(WIDE)
    assert len({p.id for p in phases}) == len(phases)


def test_every_line_compound_is_exactly_neutral_and_uses_all_elements():
    checked = set()
    for others in itertools.combinations([c for c in CATIONS if c != "Li"], 2):
        for anions in [("S",), ("S", "Cl"), ("S", "O")]:
            for metals in [others[:1], others]:
                els = Composition({e: 1 for e in ("Li", *metals, *anions)}).elements
                for c in candidates(els):
                    assert c.charge == 0, c
                    assert c.composition.elements == els
                    checked.add(c.prototype)
    assert {"pyro", "li7p3s11", "meta", "hypo", "divalent"} <= checked


def test_all_phases_have_realistic_valences():
    seen = set()
    wide = (*WIDE, "Zr", "Y")
    for p in table(World.create("anchored", 0), wide).values():
        seen.add(p.kind)
        if p.kind != "element":
            assert valence_assignments(p.composition), p.id

    assert {"ortho", "lgps", "argyrodite", "nasicon", "halide"} <= seen


def test_solution_amounts_are_linear_in_site_fractions():
    """Lets neighbouring points merge without changing the element balance."""
    rng = np.random.default_rng(1)
    for s in World.create("anchored", 0).solutions(WIDE):
        y = [rng.dirichlet(np.ones(n), 2) for n in s.shape]
        middle = tuple(v.mean(axis=0, keepdims=True) for v in y)
        mean = s.composition(tuple(y)).mean(axis=0)
        assert s.composition(middle)[0] == pytest.approx(mean, abs=1e-12), s.kind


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
    lgps = known(world, "Li10GeP2S12").log_sigma
    argyrodite = known(world, "Li6PS5Cl").log_sigma
    assert lgps > argyrodite > known(world, "Li3PS4").log_sigma
    assert argyrodite > known(world, "Li6PS5I").log_sigma + 1


def test_counterfactual_worlds_change_the_winner():
    names = ("Li10GeP2S12", "Li6PS5Cl", "Li3PS4")
    winners = set()
    for seed in range(20):
        world = World.create("counterfactual", seed)
        winners.add(max(names, key=lambda n: known(world, n).log_sigma))
    assert len(winners) == 3


PINNED = [
    ("anchored", "Li10GeP2S12", (-1.1949688332, 0.0185820657, -2.1602666709)),
    ("counterfactual", "Li6PS5Cl", (-1.3978549649, 0.0427283921, -9.1961711636)),
]


@pytest.mark.parametrize(("kind", "formula", "expected"), PINNED)
def test_world_is_pinned(kind, formula, expected):
    """Fails when any change (code or numpy) alters worlds: bump WORLD_VERSION."""
    p = known(World.create(kind, 0), formula)
    assert (p.enthalpy, p.entropy * 1e3, p.log_sigma) == pytest.approx(expected, abs=1e-6)


def test_melt_is_pinned():
    world = World.create("anchored", 0)
    melt = next(s for s in world.solutions(("Li", "P", "S")) if s.kind == "liquid")
    y = tuple(np.full((1, n), 1 / n) for n in melt.shape)
    assert melt.gibbs(y, 1000)[0] == pytest.approx(-2.0534935854, abs=1e-6)


def test_unsupported_mixtures_have_no_compounds():
    world = World.create("anchored", 0)
    assert world.exact_phases(("Li", "Ge")) == ()
    assert world.exact_phases(ANIONS[:2]) == ()
    assert world.solutions(ANIONS[:2]) == ()


def test_glass_conducts_best_at_moderate_lithium_contents():
    """Melting a lithium-rich mixture must not be an easy way to a good conductor."""
    world = World.create("anchored", 0)
    melt = next(s for s in world.solutions(("Li", "P", "S")) if s.kind == "liquid")
    li, p5 = melt.species[0].index("Li1S"), melt.species[0].index("P5S")

    def log_sigma(share):
        y = np.zeros((1, melt.shape[0]))
        y[0, li], y[0, p5] = share, 1 - share
        return melt.log_sigma((y, np.ones((1, 1)), np.ones((1, 1))))

    shares = np.linspace(0.1, 0.95, 40)
    best = shares[np.argmax([log_sigma(s) for s in shares])]
    assert best == pytest.approx(0.45, abs=0.03)
    assert log_sigma(0.9) < -8
    assert -4.5 < log_sigma(0.375) < -3.5  # Li3PS4 glass
