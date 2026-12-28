"""Reference search methods. They use the same Lab calls as an LLM agent."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace
from fractions import Fraction as F

import numpy as np

from .composition import Composition
from .elements import ANIONS, CATIONS, ELEMENTS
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


Result = tuple[float, Recipe]  # observed log sigma, recipe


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
        )
        if recipe.valid:
            return recipe


def mutate(rng: np.random.Generator, r: Recipe, t_min: float, t_max: float) -> Recipe:
    while True:
        framework, i = list(r.framework), int(rng.integers(len(r.framework)))
        e, v, n = framework[i]
        used = [x for x, *_ in framework]
        new = r
        match int(rng.integers(6)):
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
        if new != r and new.valid:
            return new


Method = Callable[[np.random.Generator, list[Result], float, float], Recipe]


def random_search(rng, results, t_min, t_max) -> Recipe:
    return random_recipe(rng, t_min, t_max)


def evolution(rng, results, t_min, t_max, *, initial=20, elite=8, explore=0.1) -> Recipe:
    """Mutate one of the best samples so far, favouring the very best."""
    if len(results) < initial or rng.random() < explore:
        return random_recipe(rng, t_min, t_max)
    top = sorted(results, key=lambda r: -r[0])[:elite]
    return mutate(rng, top[int(min(rng.integers(len(top), size=2)))][1], t_min, t_max)


METHODS: dict[str, Method] = {"random": random_search, "evolution": evolution}


def run_method(lab: Lab, name: str, seed: int, t_min: float, t_max: float) -> None:
    """Spend the lab's whole budget with one method."""
    rng = np.random.default_rng(seed)
    results: list[Result] = []
    while lab.remaining:
        recipe = METHODS[name](rng, results, t_min, t_max)
        seen = lab.synthesize(recipe.formula, recipe.temperature, f"{name} search")
        value = seen.get("log_sigma")
        # Failures and samples below the detection limit rank last.
        results.append((-np.inf if value is None else value, recipe))
