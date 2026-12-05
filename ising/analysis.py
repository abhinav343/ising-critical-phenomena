"""Statistical analysis of Monte Carlo time series.

* Integrated autocorrelation time with Sokal's automatic window
* Blocking analysis (Flyvbjerg & Petersen 1989) for honest error bars on correlated data
* Jackknife errors for non-linear estimators (susceptibility, specific heat, Binder cumulant)
* Single-histogram reweighting (Ferrenberg & Swendsen 1988) to interpolate between temperatures
"""
from __future__ import annotations

import numpy as np


def autocorr(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, float) - np.mean(x)
    n = len(x)
    f = np.fft.rfft(x, n=2 * n)
    acf = np.fft.irfft(f * np.conjugate(f))[:n]
    return acf / acf[0]


def tau_int(x: np.ndarray, c: float = 6.0) -> float:
    """Integrated autocorrelation time tau = 1/2 + sum_t rho(t), summed to the window M >= c * tau(M).

    With this convention an uncorrelated series has tau = 1/2 and the effective sample size is n / (2 tau).
    """
    rho = autocorr(x)
    tau = 0.5 + np.cumsum(rho[1:])
    for m in range(1, len(tau)):
        if m >= c * tau[m - 1]:
            return float(tau[m - 1])
    return float(tau[-1])


def blocking_error(x: np.ndarray) -> float:
    """Standard error of the mean from the plateau of the blocking transformation."""
    x = np.asarray(x, float)
    errs = []
    while len(x) >= 32:
        errs.append(np.std(x, ddof=1) / np.sqrt(len(x)))
        x = 0.5 * (x[: len(x) // 2 * 2: 2] + x[1: len(x) // 2 * 2: 2])
    errs = np.array(errs)
    # take the maximum over the last few levels (a conservative plateau estimate)
    return float(np.max(errs[max(0, len(errs) - 4):])) if len(errs) else float("nan")


def jackknife(estimator, *series, n_blocks: int = 40):
    """Jackknife mean and error of ``estimator(*series)`` using contiguous blocks (handles autocorrelation)."""
    n = len(series[0])
    edges = np.linspace(0, n, n_blocks + 1).astype(int)
    full = estimator(*series)
    vals = []
    for k in range(n_blocks):
        keep = np.ones(n, bool)
        keep[edges[k]: edges[k + 1]] = False
        vals.append(estimator(*(s[keep] for s in series)))
    vals = np.array(vals)
    bias_corrected = n_blocks * full - (n_blocks - 1) * vals.mean(axis=0)
    err = np.sqrt((n_blocks - 1) / n_blocks * np.sum((vals - vals.mean(axis=0)) ** 2, axis=0))
    return bias_corrected, err


# ---- thermodynamic estimators (per spin quantities e, m from a simulation of N = L^2 spins)
def susceptibility(m, T, N):
    """chi = N (<m^2> - <|m|>^2) / T   (the finite-size estimator using |m|)."""
    am = np.abs(m)
    return N * (np.mean(m**2) - np.mean(am) ** 2) / T


def specific_heat(e, T, N):
    return N * np.var(e) / T**2


def binder(m):
    """U4 = 1 - <m^4> / (3 <m^2>^2): 2/3 in the ordered phase, 0 in the disordered phase."""
    return 1.0 - np.mean(m**4) / (3.0 * np.mean(m**2) ** 2)


# ---- reweighting
def reweight(e, m, T0, T_new, N):
    """Single-histogram reweighting of a time series sampled at T0 to temperatures T_new.

    Weights w_t = exp(-(1/T - 1/T0) E_t) with E = N e. Returns dict of observables at each new T.
    Reliable only within about one energy standard deviation of the sampled distribution.
    """
    E = N * np.asarray(e)
    out = {k: [] for k in ("e", "abs_m", "chi", "c", "u4")}
    for T in np.atleast_1d(T_new):
        logw = -(1.0 / T - 1.0 / T0) * E
        w = np.exp(logw - logw.max())
        w /= w.sum()
        em, e2 = np.sum(w * e), np.sum(w * e**2)
        am, m2, m4 = np.sum(w * np.abs(m)), np.sum(w * m**2), np.sum(w * m**4)
        out["e"].append(em)
        out["abs_m"].append(am)
        out["chi"].append(N * (m2 - am**2) / T)
        out["c"].append(N * (e2 - em**2) / T**2)
        out["u4"].append(1 - m4 / (3 * m2**2))
    return {k: np.array(v) for k, v in out.items()}
