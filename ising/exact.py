"""Exact results for the 2D Ising model on the infinite square lattice (Onsager 1944; Yang 1952)."""
from __future__ import annotations

import numpy as np
from scipy.special import ellipk

T_C = 2.0 / np.log(1.0 + np.sqrt(2.0))      # 2.269185...
BETA_C = 1.0 / T_C

# critical exponents of the 2D Ising universality class
NU, GAMMA, BETA_EXP, ALPHA, ETA = 1.0, 7.0 / 4.0, 1.0 / 8.0, 0.0, 1.0 / 4.0


def energy_per_spin(T):
    """u(T) = -coth(2b) [1 + (2/pi)(2 tanh^2(2b) - 1) K(k)],  k = 2 sinh(2b) / cosh^2(2b).

    scipy's ellipk takes the parameter m = k^2.
    """
    b = 1.0 / np.asarray(T, dtype=float)
    k = 2.0 * np.sinh(2 * b) / np.cosh(2 * b) ** 2
    # At T_c, K diverges logarithmically while its prefactor vanishes linearly: clip to stay finite.
    kk = np.minimum(k**2, 1.0 - 1e-16)
    return -1.0 / np.tanh(2 * b) * (1.0 + 2.0 / np.pi * (2.0 * np.tanh(2 * b) ** 2 - 1.0) * ellipk(kk))


def spontaneous_magnetisation(T):
    """Yang (1952): m = (1 - sinh(2b)^-4)^(1/8) below T_c, zero above."""
    b = 1.0 / np.asarray(T, dtype=float)
    with np.errstate(invalid="ignore"):
        m = (1.0 - np.sinh(2 * b) ** -4) ** 0.125
    return np.where(np.asarray(T) < T_C, m, 0.0)
