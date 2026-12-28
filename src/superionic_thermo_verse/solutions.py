"""Solution phases: continuous site mixing in the compound energy formalism.

A structure has up to three kinds of site. Each site is shared by several
species, and the state of the phase is the set of site fractions y. Per formula
unit,

    G(y, T) = sum_abc y1_a y2_b y3_c (H_abc - T S_abc)
            + kB T sum_s n_s sum_i y_si ln y_si + sum_s sum_i<j W_s,ij y_si y_sj

where abc runs over end members (one species on every site), n_s is the number
of s sites and W describes size mismatch (> 0) or ordering (< 0). Mobile ions
follow from charge balance, so element amounts are linear in y. The melt is the
same model with one site, shared by neutral binary melts.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from functools import cached_property

import numpy as np
from numba import njit

K_B = 8.617333262e-5  # eV/K

SiteFractions = tuple[np.ndarray, np.ndarray, np.ndarray]


@dataclass(frozen=True, eq=False)
class Solution:
    kind: str
    elements: tuple[str, ...]
    species: tuple[tuple[str, ...], ...]  # labels per site, always three sites
    multiplicity: tuple[float, float, float]
    enthalpy: np.ndarray  # A x B x C, eV per formula unit
    entropy: np.ndarray  # A x B x C, eV/K, without site mixing
    amounts: np.ndarray  # A x B x C x elements
    interaction: tuple[np.ndarray, np.ndarray, np.ndarray]  # symmetric, zero diagonal
    log_sigma: Callable[[SiteFractions], float]

    @cached_property
    def shape(self) -> tuple[int, int, int]:
        a, b, c = self.enthalpy.shape
        return a, b, c

    @cached_property
    def vertices(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Site fractions of every end member, one row each."""
        grid = np.indices(self.shape).reshape(3, -1)
        a, b, c = (np.eye(n)[i] for n, i in zip(self.shape, grid))
        return a, b, c

    @cached_property
    def samples(self) -> SiteFractions:
        """Fixed spread of site fractions: near every end member, and in between."""
        rng = np.random.default_rng(0)
        near = [0.98 * v + 0.02 / n for v, n in zip(self.vertices, self.shape)]
        count = 40 * (sum(self.shape) - 2)
        spread = [
            rng.dirichlet(np.full(n, 0.6), count) if n > 1 else np.ones((count, 1))
            for n in self.shape
        ]
        a, b, c = (np.vstack(v) for v in zip(near, spread))
        return a, b, c

    @cached_property
    def freedom(self) -> int:
        """Number of independent site fractions."""
        return sum(self.shape) - 3

    def composition(self, y: SiteFractions) -> np.ndarray:
        """Element amounts per formula unit; batched over the rows of y."""
        return np.einsum("ka,kb,kc,abce->ke", *y, self.amounts)

    def enthalpy_entropy(self, y: SiteFractions) -> tuple[np.ndarray, np.ndarray]:
        h = np.einsum("ka,kb,kc,abc->k", *y, self.enthalpy)
        s = np.einsum("ka,kb,kc,abc->k", *y, self.entropy)
        for v, n, w in zip(y, self.multiplicity, self.interaction):
            h = h + 0.5 * np.einsum("ki,ij,kj->k", v, w, v)
            s = s - K_B * n * (v * np.log(np.maximum(v, 1e-300))).sum(axis=1)
        return h, s

    def gibbs(self, y: SiteFractions, temperature: float) -> np.ndarray:
        h, s = self.enthalpy_entropy(y)
        return h - temperature * s

    def minima(
        self, mu: np.ndarray, temperature: float, starts: SiteFractions
    ) -> tuple[np.ndarray, SiteFractions]:
        """Local minima of G(y) - mu.n(y), eV per formula unit, one per start.

        Only negative minima matter to the caller, so descents that clearly end
        above zero are cut short.
        """
        f = self.enthalpy - temperature * self.entropy - self.amounts @ mu
        thermal = K_B * temperature * np.array(self.multiplicity)
        a, b, c = (np.array(v) for v in starts)  # copies, changed in place
        return _descend(f, *self.interaction, thermal, a, b, c), (a, b, c)


@njit(cache=True)
def _descend(f, w1, w2, w3, thermal, y1, y2, y3):
    """Lower the energy of every row, one site at a time; returns the energies.

    With the other sites fixed the energy is linear plus ideal mixing, minimised
    by a Boltzmann distribution. Interactions are linearised, with a proximal
    term where they are attractive, so every step lowers the energy.
    """
    out = np.empty(len(y1))
    for k in range(len(y1)):
        a, b, c = y1[k], y2[k], y3[k]
        value, last = np.inf, np.inf
        for _ in range(3000):
            field = np.zeros(len(a))
            for i in range(len(a)):
                for j in range(len(b)):
                    for m in range(len(c)):
                        field[i] += f[i, j, m] * b[j] * c[m]
            _boltzmann(field, w1, thermal[0], a)
            field = np.zeros(len(b))
            for i in range(len(a)):
                for j in range(len(b)):
                    for m in range(len(c)):
                        field[j] += f[i, j, m] * a[i] * c[m]
            _boltzmann(field, w2, thermal[1], b)
            field = np.zeros(len(c))
            for i in range(len(a)):
                for j in range(len(b)):
                    for m in range(len(c)):
                        field[m] += f[i, j, m] * a[i] * b[j]
            _boltzmann(field, w3, thermal[2], c)
            new = _mixing(w1, thermal[0], a) + _mixing(w2, thermal[1], b)
            new += _mixing(w3, thermal[2], c)
            for m in range(len(c)):
                new += field[m] * c[m]
            step, value = value - new, new
            # Steps shrink geometrically: estimate what is left to gain.
            ratio = min(0.995, step / last) if last < np.inf and last > 0 else 0.995
            left = step * ratio / (1 - ratio)
            last = step
            if left < 1e-10 or value - 20 * left > 1e-6:
                break
        out[k] = value
    return out


@njit(cache=True)
def _boltzmann(field, w, thermal, y):
    n = len(y)
    if n == 1:
        return
    proximal = max(0.0, -w.min())
    exponent = np.empty(n)
    for i in range(n):
        total = field[i]
        for j in range(n):
            total += w[i, j] * y[j]
        if proximal > 0:
            total -= proximal * np.log(max(y[i], 1e-300))
        exponent[i] = -total / (thermal + proximal)
    exponent -= exponent.max()
    total = 0.0
    for i in range(n):
        y[i] = np.exp(exponent[i])
        total += y[i]
    y /= total


@njit(cache=True)
def _mixing(w, thermal, y):
    """Mixing entropy and interaction energy of one site."""
    out = 0.0
    for i in range(len(y)):
        if y[i] > 0:
            out += thermal * y[i] * np.log(y[i])
        for j in range(i):
            out += w[i, j] * y[i] * y[j]
    return out


def row(y: SiteFractions, k: int) -> SiteFractions:
    return y[0][k : k + 1], y[1][k : k + 1], y[2][k : k + 1]
