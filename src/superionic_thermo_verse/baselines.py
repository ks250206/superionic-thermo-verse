"""Reference search methods. They use the same Lab calls as an LLM agent."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, replace
from fractions import Fraction as F

import numpy as np

from .composition import Composition
from .elements import ANIONS, CATIONS, ELEMENTS
from .equilibrium import ROUTES
from .lab import Lab

_FRAMEWORK = tuple(c for c in CATIONS if c != "Li")
_GUESTS = tuple(a for a in ANIONS if a != "S")
_MAX_FRAMEWORK = 3
_T_STEP = 50


@dataclass(frozen=True)
class Recipe:
    """A charge-balanced proposal in small whole numbers, as a chemist would write it."""

    lithium: int
    framework: tuple[tuple[str, int, int], ...]  # (element, valence, count)
    guests: tuple[tuple[str, int], ...]  # anions other than S
    temperature: float
    method: str

    @property
    def sulfur(self) -> F:
        charge = self.lithium + sum(v * n for _, v, n in self.framework)
        return F(charge + sum(ELEMENTS[a].valences[0] * n for a, n in self.guests), 2)

    @property
    def valid(self) -> bool:
        guests = sum(n for _, n in self.guests)
        return self.lithium > 0 and self.sulfur > 0 and self.sulfur >= guests

    @property
    def formula(self) -> str:
        amounts = {"Li": F(self.lithium), "S": self.sulfur}
        amounts |= {e: F(n) for e, _, n in self.framework} | {a: F(n) for a, n in self.guests}
        return Composition(amounts).formula


# Observed log sigma (-inf below the detection limit, None if the synthesis failed), recipe.
Result = tuple[float | None, Recipe]


def _pick(rng: np.random.Generator, options):
    return options[int(rng.integers(len(options)))]


def _ion(rng: np.random.Generator, exclude=()) -> tuple[str, int]:
    e = _pick(rng, [c for c in _FRAMEWORK if c not in exclude])
    return e, _pick(rng, ELEMENTS[e].valences)


def random_recipe(rng: np.random.Generator, t_min: float, t_max: float) -> Recipe:
    while True:
        framework: list[tuple[str, int, int]] = []
        for _ in range(int(rng.integers(1, _MAX_FRAMEWORK + 1))):
            e, v = _ion(rng, [x for x, *_ in framework])
            framework.append((e, v, int(rng.integers(1, 5))))
        size = sum(n for *_, n in framework)
        guests = rng.choice(_GUESTS, int(rng.choice(3, p=[0.5, 0.4, 0.1])), replace=False)
        recipe = Recipe(
            int(rng.integers(1, 7 * size)),
            tuple(framework),
            tuple((str(a), int(rng.integers(1, 2 * size + 1))) for a in guests),
            t_min + _T_STEP * int(rng.integers((t_max - t_min) // _T_STEP + 1)),
            _pick(rng, ROUTES),
        )
        if recipe.valid:
            return recipe


def mutate(rng: np.random.Generator, r: Recipe, t_min: float, t_max: float) -> Recipe:
    while True:
        framework, i = list(r.framework), int(rng.integers(len(r.framework)))
        e, v, n = framework[i]
        used = [x for x, *_ in framework]
        new = r
        match int(rng.integers(7)):
            case 0:
                new = replace(r, lithium=r.lithium + int(_pick(rng, (-3, -2, -1, 1, 2, 3))))
            case 1:
                framework[i] = (e, v, max(1, n + int(_pick(rng, (-1, 1)))))
                new = replace(r, framework=tuple(framework))
            case 2:  # substitute an element
                framework[i] = (*_ion(rng, used), n)
                new = replace(r, framework=tuple(framework))
            case 3:  # add or remove a framework element
                if len(framework) > 1 and rng.random() < 0.5:
                    del framework[i]
                elif len(framework) < _MAX_FRAMEWORK:
                    framework.append((*_ion(rng, used), 1))
                new = replace(r, framework=tuple(framework))
            case 4:  # change the guest anion or its amount
                if rng.random() < 0.3:
                    guests: tuple[tuple[str, int], ...] = ()
                elif r.guests and rng.random() < 0.5:
                    a, m = r.guests[0]
                    guests = ((a, max(1, m + int(_pick(rng, (-1, 1))))), *r.guests[1:])
                else:
                    guests = ((_pick(rng, _GUESTS), int(rng.integers(1, 4))),)
                new = replace(r, guests=guests)
            case 5:
                t = r.temperature + _T_STEP * int(rng.integers(-3, 4))
                new = replace(r, temperature=min(t_max, max(t_min, t)))
            case 6:
                new = replace(r, method=_pick(rng, ROUTES))
        if new != r and new.valid:
            return new


def _best(results: list[Result], n: int) -> list[Result]:
    return sorted(results, key=lambda r: -np.inf if r[0] is None else r[0], reverse=True)[:n]


Method = Callable[[np.random.Generator, list[Result], float, float], Recipe]


def random_search(rng, results, t_min, t_max) -> Recipe:
    return random_recipe(rng, t_min, t_max)


def evolution(rng, results, t_min, t_max, *, initial=20, elite=8, explore=0.1) -> Recipe:
    """Mutate one of the best samples so far, favouring the very best."""
    if len(results) < initial or rng.random() < explore:
        return random_recipe(rng, t_min, t_max)
    top = _best(results, elite)
    return mutate(rng, top[int(min(rng.integers(len(top), size=2)))][1], t_min, t_max)


def bayesian(rng, results, t_min, t_max, *, initial=15, pool=200, elite=8, children=30) -> Recipe:
    """Gaussian process on chemical descriptors; picks the largest expected improvement."""
    if len(results) < initial:
        return random_recipe(rng, t_min, t_max)
    top = _best(results, elite)
    options = [random_recipe(rng, t_min, t_max) for _ in range(pool)]
    options += [mutate(rng, r, t_min, t_max) for _, r in top for _ in range(children)]
    tried = {r for _, r in results}
    options = [o for o in dict.fromkeys(options) if o not in tried]
    # Failures say nothing about the sample; unmeasurably low values do.
    known = [(max(v, _FLOOR), r) for v, r in results if v is not None]
    x = np.array([_descriptors(r) for _, r in known])
    y = np.array([v for v, _ in known])
    mean, sd = _predict(x, y, np.array([_descriptors(o) for o in options]))
    z = (mean - y.max()) / sd
    density = np.exp(-0.5 * z**2) / math.sqrt(2 * math.pi)
    cumulative = 0.5 * (1 + np.array([math.erf(v / math.sqrt(2)) for v in z]))
    return options[int(np.argmax((mean - y.max()) * cumulative + sd * density))]


_FLOOR = -10.0


def _descriptors(r: Recipe) -> np.ndarray:
    """What a chemist would compare: averages over the framework, anions, and process.

    The factors make a chemically meaningful change about one unit long.
    """
    amounts = Composition.parse(r.formula)
    share = {e: amounts.fraction(e) for e in amounts.elements}
    anions = sum(share.get(a, 0.0) for a in ANIONS)
    weights = np.array([n for *_, n in r.framework], dtype=float)
    weights /= weights.sum()
    valence = np.array([v for _, v, _ in r.framework])
    radius = np.array([ELEMENTS[e].ion(v).radius for e, v, _ in r.framework])
    negativity = np.array([ELEMENTS[e].electronegativity for e, *_ in r.framework])
    mean_valence = float(weights @ valence)
    metals = dict(zip((e for e, *_ in r.framework), weights))
    return np.array(
        [
            8 * share["Li"],
            6 * anions,
            4 * float(weights @ radius),
            1.5 * float(weights @ negativity),
            0.7 * mean_valence,
            math.sqrt(float(weights @ (valence - mean_valence) ** 2)),
            r.temperature / 250,
            float(r.method == "milling"),
            *(2 * share.get(a, 0.0) / anions for a in _GUESTS),
            *(0.8 * float(metals.get(m, 0.0)) for m in _FRAMEWORK),
        ]
    )


def _predict(x: np.ndarray, y: np.ndarray, new: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Mean and standard deviation of a Matern-5/2 process; length scale by likelihood."""
    centre, scale = y.mean(), max(y.std(), 0.1)
    t = (y - centre) / scale
    best = None
    for length in (0.7, 1.2, 2.0, 3.5):
        k = _matern(x, x, length) + (0.01 + (0.1 / scale) ** 2) * np.eye(len(x))
        lower = np.linalg.cholesky(k)
        alpha = np.linalg.solve(lower.T, np.linalg.solve(lower, t))
        likelihood = -0.5 * float(t @ alpha) - float(np.log(np.diag(lower)).sum())
        if best is None or likelihood > best[0]:
            best = (likelihood, length, lower, alpha)
    _, length, lower, alpha = best
    cross = _matern(new, x, length)
    variance = 1 - (np.linalg.solve(lower, cross.T) ** 2).sum(axis=0)
    return centre + scale * (cross @ alpha), scale * np.sqrt(np.maximum(variance, 1e-6))


def _matern(a: np.ndarray, b: np.ndarray, length: float) -> np.ndarray:
    square = (a**2).sum(1)[:, None] + (b**2).sum(1)[None, :] - 2 * a @ b.T
    d = np.sqrt(5 * np.maximum(square, 0)) / length
    return (1 + d + d**2 / 3) * np.exp(-d)


METHODS: dict[str, Method] = {
    "random": random_search,
    "evolution": evolution,
    "bayesian": bayesian,
}


def run_method(lab: Lab, name: str, seed: int, t_min: float, t_max: float) -> None:
    """Spend the lab's whole budget with one method."""
    rng = np.random.default_rng(seed)
    results: list[Result] = []
    while lab.remaining:
        recipe = METHODS[name](rng, results, t_min, t_max)
        seen = lab.synthesize(recipe.formula, recipe.temperature, f"{name} search", recipe.method)
        value = seen.get("log_sigma", None)
        if value is None and seen["outcome"] == "ok":
            value = -np.inf
        results.append((value, recipe))
