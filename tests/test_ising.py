import itertools

import numpy as np
import pytest

from ising import analysis, exact, mc


def enumerate_lattice(L):
    """Exact energies and magnetisations of all 2^(L^2) states of a periodic L x L lattice."""
    es, ms = [], []
    for bits in itertools.product((-1, 1), repeat=L * L):
        s = np.array(bits, dtype=np.int64).reshape(L, L)
        es.append(mc.energy(s))
        ms.append(s.sum())
    return np.array(es), np.array(ms, float)


E4, M4 = enumerate_lattice(4)


def exact_averages(T):
    w = np.exp(-(E4 - E4.min()) / T)
    w /= w.sum()
    N = 16
    return np.sum(w * E4) / N, np.sum(w * (M4 / N) ** 2)


@pytest.mark.parametrize("T", [1.5, 2.27, 3.5])
def test_metropolis_matches_exact_enumeration(T):
    mc.seed(1)
    s = mc.random_lattice(4, np.random.default_rng(0))
    e, m = mc.run_metropolis(s, 1 / T, 2000, 200_000, 1)
    e_ex, m2_ex = exact_averages(T)
    assert e.mean() == pytest.approx(e_ex, abs=5 * analysis.blocking_error(e) + 2e-3)
    assert np.mean(m**2) == pytest.approx(m2_ex, abs=5 * analysis.blocking_error(m**2) + 2e-3)


@pytest.mark.parametrize("T", [1.5, 2.27, 3.5])
def test_wolff_matches_exact_enumeration(T):
    mc.seed(2)
    s = mc.random_lattice(4, np.random.default_rng(1))
    e, m, _ = mc.run_wolff(s, 1 / T, 2000, 200_000, 1)
    e_ex, m2_ex = exact_averages(T)
    assert e.mean() == pytest.approx(e_ex, abs=5 * analysis.blocking_error(e) + 2e-3)
    assert np.mean(m**2) == pytest.approx(m2_ex, abs=5 * analysis.blocking_error(m**2) + 2e-3)


def test_reweighting_matches_exact_enumeration():
    mc.seed(3)
    s = mc.random_lattice(4, np.random.default_rng(2))
    T0, T1 = 2.4, 2.25
    e, m, _ = mc.run_wolff(s, 1 / T0, 2000, 400_000, 1)
    rw = analysis.reweight(e, m, T0, [T1], 16)
    e_ex, _ = exact_averages(T1)
    assert rw["e"][0] == pytest.approx(e_ex, abs=0.01)


def test_exact_solution_limits():
    assert exact.T_C == pytest.approx(2.269185314, rel=1e-9)
    assert exact.energy_per_spin(exact.T_C * (1 - 1e-9)) == pytest.approx(-np.sqrt(2), abs=1e-4)
    assert exact.energy_per_spin(0.5) == pytest.approx(-2.0, abs=1e-6)
    assert exact.spontaneous_magnetisation(1.0) == pytest.approx(1.0, abs=1e-3)
    assert exact.spontaneous_magnetisation(3.0) == 0.0


def test_large_lattice_energy_matches_onsager_away_from_tc():
    mc.seed(4)
    for T in (1.8, 3.2):
        s = np.ones((48, 48), dtype=np.int64)
        e, _, _ = mc.run_wolff(s, 1 / T, 2000, 4000, 5)
        assert e.mean() == pytest.approx(float(exact.energy_per_spin(T)), abs=0.01)


def test_tau_int_ar1():
    # x_t = phi x_{t-1} + noise has tau_int = (1 + phi) / (2 (1 - phi)) in the 1/2 + sum convention
    rng = np.random.default_rng(5)
    phi, n = 0.8, 400_000
    x = np.empty(n); x[0] = 0
    eps = rng.normal(size=n)
    for t in range(1, n):
        x[t] = phi * x[t - 1] + eps[t]
    assert analysis.tau_int(x) == pytest.approx((1 + phi) / (2 * (1 - phi)), rel=0.08)


def test_blocking_error_exceeds_naive_error_for_correlated_data():
    rng = np.random.default_rng(6)
    x = np.convolve(rng.normal(size=100_000), np.ones(50) / 50, mode="same")
    naive = x.std() / np.sqrt(len(x))
    assert analysis.blocking_error(x) > 3 * naive


def test_binder_cumulant_limits():
    assert analysis.binder(np.ones(100)) == pytest.approx(2 / 3)
    g = np.random.default_rng(7).normal(size=1_000_000)
    assert analysis.binder(g) == pytest.approx(0.0, abs=0.01)
