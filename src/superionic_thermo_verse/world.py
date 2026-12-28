"""Synthetic phase worlds: energies and room-temperature conductivities.

All values are synthetic. A world is a pure function of its parameters and seed.
Phases containing exactly an element set are generated from (world, element set)
only, so a phase is identical whichever larger system it is viewed from.
"""

from __future__ import annotations

import hashlib
import itertools
import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from fractions import Fraction as F
from functools import cached_property

import numpy as np
from scipy.optimize import linprog

from .composition import Composition
from .elements import ANIONS, CATIONS, ELEMENTS, HALIDES, ordered
from .prototypes import Candidate, candidates

# Bump whenever a change alters any phase, energy or conductivity.
WORLD_VERSION = "0.1"

T_ROOM = 300.0
LOG_SIGMA_FLOOR = -12.0
LOG_SIGMA_CEILING = -1.0

# Pauling's (electronegativity difference)^2 overestimates very ionic bonds, most
# of all for O and F. b = d^2 / (1 + d^2 / c) saturates it per anion.
_SATURATION = {"O": 8.0, "F": 22.0}
_SATURATION_DEFAULT = 40.0


@dataclass(frozen=True)
class PrototypeParams:
    # Formation enthalpy added to the general acid-base trend, eV/atom.
    enthalpy: float
    # Entropy beyond ideal site mixing (mobile-ion disorder), meV/(atom K).
    entropy: float
    # log10 sigma(300 K, S/cm) for an ideal framework, and the framework size it likes.
    log_sigma: float
    best_radius: float = 0.35


_ANCHORED_PROTOTYPES: Mapping[str, PrototypeParams] = {
    "ortho": PrototypeParams(0.000, 0.000, -4.6, 0.55),
    "lgps": PrototypeParams(0.002, 0.012, -2.2, 0.25),
    "argyrodite": PrototypeParams(0.026, 0.030, -5.2, 0.25),
    "pyro": PrototypeParams(0.002, 0.000, -6.5, 0.17),
    "li7p3s11": PrototypeParams(0.022, 0.004, -2.6, 0.17),
    "hypo": PrototypeParams(-0.010, 0.000, -8.0, 0.30),
    "meta": PrototypeParams(0.000, 0.000, -6.5, 0.40),
    "layered": PrototypeParams(0.000, 0.000, -7.5, 0.60),
    "nasicon": PrototypeParams(0.000, 0.004, -4.8, 0.61),
    "divalent": PrototypeParams(0.000, 0.004, -5.0, 0.60),
    "halide": PrototypeParams(-0.030, 0.006, -3.4, 0.80),
    "antiperovskite": PrototypeParams(0.004, 0.006, -5.5, 0.35),
}


@dataclass(frozen=True)
class WorldParams:
    """Chemical trends of a world. Energies in eV/atom unless noted."""

    prototypes: Mapping[str, PrototypeParams] = field(
        default_factory=lambda: dict(_ANCHORED_PROTOTYPES)
    )
    acid_base: float = 0.10  # stabilisation of basic + acidic sulfides
    strain: float = 1.5  # cost of size mismatch on a shared site
    enthalpy_noise: float = 0.002
    line_enthalpy: float = 0.020  # mean offset of unnamed line compounds
    line_noise: float = 0.025
    # Conductivity trends (log10 units)
    size_penalty: float = 12.0  # per angstrom^2 of framework radius from best
    antisite_gain: float = 2.4  # S/halide disorder
    vacancy_gain: float = 1.0  # halide excess beyond one per formula unit
    anion_softness: float = 1.5  # per angstrom of mean chalcogen radius above S
    conductivity_noise: float = 0.15
    line_log_sigma: float = -7.5
    mixing_penalty: float = 0.5  # multiphase samples


def anchored() -> WorldParams:
    """Trends whose ranking loosely follows known sulfide electrolytes."""
    return WorldParams()


def counterfactual(seed: int) -> WorldParams:
    """Same kinds of rules, but which chemistry conducts is redrawn from the seed."""
    rng = keyed_rng("counterfactual", seed)
    names = sorted(_ANCHORED_PROTOTYPES)
    donors = [names[i] for i in rng.permutation(len(names))]
    prototypes = {}
    for name, donor in zip(names, donors):
        own = _ANCHORED_PROTOTYPES[name]
        prototypes[name] = PrototypeParams(
            enthalpy=own.enthalpy + float(rng.normal(0, 0.006)),
            entropy=max(0.0, own.entropy + float(rng.normal(0, 0.008))),
            log_sigma=_ANCHORED_PROTOTYPES[donor].log_sigma + float(rng.normal(0, 0.4)),
            best_radius=float(rng.uniform(0.15, 0.75)),
        )
    base = WorldParams()
    return WorldParams(
        prototypes=prototypes,
        acid_base=float(rng.uniform(0.08, 0.12)),
        strain=float(rng.uniform(1.0, 2.5)),
        enthalpy_noise=0.004,
        line_enthalpy=base.line_enthalpy,
        line_noise=base.line_noise,
        size_penalty=float(rng.uniform(6, 18)),
        antisite_gain=float(rng.uniform(-1.5, 3.0)),
        vacancy_gain=float(rng.uniform(-1.0, 1.5)),
        anion_softness=float(rng.uniform(-3.0, 3.0)),
        conductivity_noise=0.2,
        line_log_sigma=base.line_log_sigma + float(rng.normal(0, 0.5)),
        mixing_penalty=base.mixing_penalty,
    )


@dataclass(frozen=True)
class Phase:
    id: str
    kind: str  # "element", "binary", "line" or a prototype name
    composition: Composition
    enthalpy: float  # eV/atom, relative to the elements
    entropy: float  # eV/(atom K), relative to the elements
    log_sigma: float  # Li-ion conductivity at 300 K, log10 S/cm
    volume: float  # angstrom^3/atom, from ionic radii

    def gibbs(self, temperature: float) -> float:
        return self.enthalpy - temperature * self.entropy


class World:
    """Lazily generated phases for any subset of the element table."""

    def __init__(self, params: WorldParams | None = None, seed: int = 0, name: str = "anchored"):
        self.params = params or anchored()
        self.seed = seed
        self.name = name
        self._cache: dict[tuple[str, ...], tuple[Phase, ...]] = {}

    @classmethod
    def create(cls, kind: str, seed: int = 0) -> World:
        if kind == "anchored":
            return cls(anchored(), seed, kind)
        if kind == "counterfactual":
            return cls(counterfactual(seed), seed, kind)
        raise ValueError(f"unknown world kind: {kind}")

    @cached_property
    def key(self) -> tuple[object, ...]:
        return (WORLD_VERSION, self.name, self.seed)

    def _rng(self, *key: object) -> np.random.Generator:
        return keyed_rng(*self.key, *key)

    def phases(self, elements) -> list[Phase]:
        """Every phase whose elements are all in ``elements``."""
        els = ordered(elements)
        return [
            p
            for size in range(1, len(els) + 1)
            for subset in itertools.combinations(els, size)
            for p in self.exact_phases(subset)
        ]

    def exact_phases(self, elements) -> tuple[Phase, ...]:
        """Phases containing every element in ``elements`` and no other."""
        els = ordered(elements)
        if els not in self._cache:
            self._cache[els] = tuple(self._generate(els))
        return self._cache[els]

    def _generate(self, els: tuple[str, ...]) -> list[Phase]:
        if len(els) == 1:
            return [self._element(els[0])]
        cations = [e for e in els if e in CATIONS]
        anions = [e for e in els if e in ANIONS]
        if not cations or not anions:
            return []  # intermetallics and S-Cl type molecules are not modelled
        if len(cations) == 1 and len(anions) == 1:
            return self._binaries(cations[0], anions[0])
        out = [self._prototype(c) for c in candidates(els)]
        out += self._line_compounds(cations, anions)
        return out

    def _element(self, e: str) -> Phase:
        volume = _volume({e: F(1)})
        return Phase(e, "element", Composition({e: 1}), 0.0, 0.0, LOG_SIGMA_FLOOR, volume)

    def _binaries(self, cation: str, anion: str) -> list[Phase]:
        z = -ELEMENTS[anion].valences[0]
        out = []
        for v in ELEMENTS[cation].valences:
            g = math.gcd(v, z)
            comp = Composition({cation: z // g, anion: v // g})
            cats, ans = ((cation, v, F(z // g)),), ((anion, F(v // g)),)
            h = reference_energy(cats, ans) / float(comp.atoms)
            pid = f"binary:{comp.formula}"
            ls = -9.0 + float(self._rng("binary", pid).normal(0, 0.5))
            if cation != "Li":
                ls = LOG_SIGMA_FLOOR
            out.append(Phase(pid, "binary", comp, h, 0.0, ls, _volume(comp.amounts)))
        return out

    def _prototype(self, c: Candidate) -> Phase:
        p, pp = self.params, self.params.prototypes[c.prototype]
        comp = c.composition
        atoms = float(comp.atoms)
        pid = f"{c.prototype}:{comp.formula}"
        # One draw per solution series, so neighbouring compositions stay smooth.
        rng = self._rng("series", c.prototype, *comp.elements)
        h = (
            reference_energy(c.cations, c.anions) / atoms
            - p.acid_base * acid_base_strength(c.cations, c.anions)
            + pp.enthalpy
            + p.strain * c.mismatch**2
            + float(rng.normal(0, p.enthalpy_noise))
        )
        s = pp.entropy * 1e-3 + c.mixing_entropy / atoms
        if "Li" not in comp.elements:
            log_sigma = LOG_SIGMA_FLOOR
        else:
            chalcogens = [(ELEMENTS[a].ions[0].radius, n) for a, n in c.anions if a not in HALIDES]
            soft = 0.0
            if chalcogens:
                total = sum(n for _, n in chalcogens)
                soft = sum(r * float(n / total) for r, n in chalcogens) - 1.84
            misfit = c.framework_radius - pp.best_radius if c.framework_radius else 0.0
            log_sigma = (
                pp.log_sigma
                - p.size_penalty * misfit**2
                + p.antisite_gain * c.antisite * min(1.0, c.halide)
                + p.vacancy_gain * max(0.0, c.halide - 1.0)
                + p.anion_softness * soft
                + float(rng.normal(0, p.conductivity_noise))
            )
        return Phase(pid, c.prototype, comp, h, s, _clip(log_sigma), _volume(comp.amounts))

    def _line_compounds(self, cations: list[str], anions: list[str]) -> list[Phase]:
        """A few unnamed competing compounds per element set."""
        p = self.params
        order = len(cations) + len(anions)
        if len(anions) > 2 or order > 5:
            return []
        rng = self._rng("lines", *cations, *anions)
        out: dict[str, Phase] = {}
        for _ in range(rng.poisson({3: 1.2, 4: 0.5, 5: 0.1}[order])):
            cats = []
            for c in cations:
                vs = ELEMENTS[c].valences
                cats.append((c, int(vs[rng.integers(len(vs))]), F(int(rng.integers(1, 5)))))
            charge = sum((v * n for _, v, n in cats), F(0))
            share = F(1) if len(anions) == 1 else F(int(rng.integers(1, 4)), 4)
            shares = (share,) if len(anions) == 1 else (share, 1 - share)
            ans = tuple((a, charge * w / -ELEMENTS[a].valences[0]) for a, w in zip(anions, shares))
            comp = Composition({**{c: n for c, _, n in cats}, **dict(ans)})
            offset = float(rng.normal(p.line_enthalpy, p.line_noise))
            entropy = max(0.0, float(rng.normal(0.004, 0.006))) * 1e-3
            ls = p.line_log_sigma + float(rng.normal(0, 1.0))
            h = (
                reference_energy(tuple(cats), ans) / float(comp.atoms)
                - p.acid_base * acid_base_strength(tuple(cats), ans)
                + offset
            )
            pid = f"line:{comp.formula}"
            ls = _clip(ls) if "Li" in cations else LOG_SIGMA_FLOOR
            out.setdefault(pid, Phase(pid, "line", comp, h, entropy, ls, _volume(comp.amounts)))
        return list(out.values())


Cations = tuple[tuple[str, int, F], ...]
Anions = tuple[tuple[str, F], ...]


def bond_energy(cation: str, anion: str) -> float:
    """Energy per unit of transferred charge, eV (negative = bound)."""
    d2 = (ELEMENTS[anion].electronegativity - ELEMENTS[cation].electronegativity) ** 2
    return -d2 / (1 + d2 / _SATURATION.get(anion, _SATURATION_DEFAULT))


def reference_energy(cations: Cations, anions: Anions) -> float:
    """Energy of the best mixture of binaries, eV per formula unit.

    Cation charge is assigned to anions so that the total bond energy is lowest
    (Li-Cl + P-S rather than Li-S + P-Cl). Averaging over anions instead would
    make every mixed-anion compound spuriously unstable.
    """
    q = [float(v * n) for _, v, n in cations]
    w = [float(-ELEMENTS[a].valences[0] * n) for a, n in anions]
    b = np.array([[bond_energy(c, a) for a, _ in anions] for c, _, _ in cations])
    cost = sum(ELEMENTS[c].ion(v).cost * float(n) for c, v, n in cations)
    if len(q) == 1:
        return cost + float(b[0] @ w)
    if len(w) == 1:
        return cost + float(b[:, 0] @ q)
    if len(w) == 2:
        # Two anions: fill the first with the cations that prefer it most.
        preference = b[:, 0] - b[:, 1]
        left, total = w[0], float(b[:, 1] @ q)
        for i in np.argsort(preference, kind="stable"):
            t = min(left, q[i])
            total += t * float(preference[i])
            left -= t
        return cost + total
    n, m = b.shape
    rows = np.vstack([np.repeat(np.eye(n), m, axis=1), np.tile(np.eye(m), n)])
    r = linprog(b.ravel(), A_eq=rows, b_eq=q + w, method="highs")
    if not r.success:
        raise RuntimeError(f"bond assignment failed: {r.message}")
    return cost + float(r.fun)


def acid_base_strength(cations: Cations, anions: Anions) -> float:
    """0..~1: how strongly basic (Li2S) and acidic (P2S5) parts neutralise.

    Charge bound to halides does not take part, so it is removed first, starting
    from the most basic cation.
    """
    bound = float(sum((n for a, n in anions if a in HALIDES), F(0)))
    halide_atoms = bound
    charges = sorted((ELEMENTS[c].electronegativity, float(v * n)) for c, v, n in cations)
    rest = []
    for en, q in charges:
        t = min(q, bound)
        bound -= t
        if q - t > 1e-12:
            rest.append((en, q - t))
    total = sum(q for _, q in rest)
    if total == 0:
        return 0.0
    atoms = float(sum(n for *_, n in cations) + sum(n for _, n in anions))
    pairs = sum(
        4 * qa * qb / total**2 * min(1.2, eb - ea)
        for (ea, qa), (eb, qb) in itertools.combinations(rest, 2)
    )
    return pairs * max(0.0, atoms - 2 * halide_atoms) / atoms


def _volume(amounts: Mapping[str, F]) -> float:
    total = sum(amounts.values())
    r3 = sum(float(n / total) * ELEMENTS[e].ions[-1].radius ** 3 for e, n in amounts.items())
    return 4 / 3 * math.pi * r3 / 0.7


def _clip(log_sigma: float) -> float:
    return min(LOG_SIGMA_CEILING, max(LOG_SIGMA_FLOOR, log_sigma))


def keyed_rng(*key: object) -> np.random.Generator:
    """Random stream that depends only on the key, not on call order or process."""
    digest = hashlib.blake2b(repr(key).encode(), digest_size=16).digest()
    return np.random.default_rng(int.from_bytes(digest, "little"))
