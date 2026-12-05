"""Monte Carlo for the 2D Ising model on an L x L square lattice with periodic boundaries.

H = -J sum_<ij> s_i s_j  (J = 1, k_B = 1, no field)

* Metropolis single-spin flips with a checkerboard sweep (Metropolis et al. 1953)
* Wolff single-cluster updates (Wolff 1989), which almost eliminate critical slowing down

All kernels are compiled with numba; one Metropolis sweep of a 64 x 64 lattice takes ~20 microseconds.
"""
from __future__ import annotations

import numpy as np
from numba import njit


@njit(cache=True)
def seed(s: int):
    np.random.seed(s)


@njit(cache=True)
def energy(spins) -> float:
    """Total energy (each bond counted once)."""
    L = spins.shape[0]
    e = 0
    for i in range(L):
        for j in range(L):
            e -= spins[i, j] * (spins[(i + 1) % L, j] + spins[i, (j + 1) % L])
    return float(e)


@njit(cache=True)
def metropolis_sweep(spins, beta: float):
    """One sweep = L^2 attempted flips, in checkerboard order."""
    L = spins.shape[0]
    # acceptance probabilities for the possible energy changes dE = 4, 8
    a4, a8 = np.exp(-4.0 * beta), np.exp(-8.0 * beta)
    for parity in range(2):
        for i in range(L):
            for j in range((i + parity) % 2, L, 2):
                nn = spins[(i + 1) % L, j] + spins[(i - 1) % L, j] + spins[i, (j + 1) % L] + spins[i, (j - 1) % L]
                de = 2 * spins[i, j] * nn
                if de <= 0 or (de == 4 and np.random.random() < a4) or (de == 8 and np.random.random() < a8):
                    spins[i, j] = -spins[i, j]


@njit(cache=True)
def wolff_update(spins, p_add: float, stack_i, stack_j) -> int:
    """Grow and flip one Wolff cluster; returns its size. p_add = 1 - exp(-2 beta)."""
    L = spins.shape[0]
    i0, j0 = np.random.randint(L), np.random.randint(L)
    s0 = spins[i0, j0]
    spins[i0, j0] = -s0
    top = 0
    stack_i[0], stack_j[0] = i0, j0
    top = 1
    size = 1
    while top > 0:
        top -= 1
        i, j = stack_i[top], stack_j[top]
        for k in range(4):
            if k == 0:
                ni, nj = (i + 1) % L, j
            elif k == 1:
                ni, nj = (i - 1) % L, j
            elif k == 2:
                ni, nj = i, (j + 1) % L
            else:
                ni, nj = i, (j - 1) % L
            if spins[ni, nj] == s0 and np.random.random() < p_add:
                spins[ni, nj] = -s0          # flip on adding, so it cannot be added twice
                stack_i[top], stack_j[top] = ni, nj
                top += 1
                size += 1
    return size


@njit(cache=True)
def run_metropolis(spins, beta: float, n_therm: int, n_meas: int, every: int):
    """Returns per-spin energy and magnetisation time series (one entry per ``every`` sweeps)."""
    N = spins.size
    for _ in range(n_therm):
        metropolis_sweep(spins, beta)
    e = np.empty(n_meas)
    m = np.empty(n_meas)
    for t in range(n_meas):
        for _ in range(every):
            metropolis_sweep(spins, beta)
        e[t] = energy(spins) / N
        m[t] = spins.sum() / N
    return e, m


@njit(cache=True)
def run_wolff(spins, beta: float, n_therm: int, n_meas: int, clusters_per_meas: int):
    """Wolff time series. Also returns the mean cluster size (to convert to sweep units)."""
    N = spins.size
    p_add = 1.0 - np.exp(-2.0 * beta)
    si = np.empty(N, np.int64)
    sj = np.empty(N, np.int64)
    for _ in range(n_therm):
        wolff_update(spins, p_add, si, sj)
    e = np.empty(n_meas)
    m = np.empty(n_meas)
    total = 0
    for t in range(n_meas):
        for _ in range(clusters_per_meas):
            total += wolff_update(spins, p_add, si, sj)
        e[t] = energy(spins) / N
        m[t] = spins.sum() / N
    return e, m, total / (n_meas * clusters_per_meas)


def random_lattice(L: int, rng=None) -> np.ndarray:
    rng = rng or np.random.default_rng()
    return rng.choice(np.array([-1, 1], dtype=np.int8), size=(L, L)).astype(np.int64)


def mean_cluster_size(L: int, beta: float, n: int = 2000, s: int = 0) -> float:
    """Mean Wolff cluster size <|C|> at a given temperature (used to choose measurement spacing)."""
    seed(s)
    spins = np.ones((L, L), dtype=np.int64)
    _, _, c = run_wolff(spins, beta, n // 2, n // 2, 1)
    return c
