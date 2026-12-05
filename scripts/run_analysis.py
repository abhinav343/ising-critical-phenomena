"""Finite-size scaling analysis of the 2D Ising simulations.

Reads results/series/*.npz and results/dynamics.npz (from run_simulations.py) and measures:
  * T_c from Binder-cumulant crossings and from the drift of the susceptibility peak
  * gamma/nu from the susceptibility peak height, beta/nu from <|m|> at T_c, nu from the peak drift
  * the logarithmic divergence of the specific heat (alpha = 0)
  * the dynamic exponent z for Metropolis and Wolff dynamics
and compares everything with the exact Onsager/Yang results.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import brentq, curve_fit

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ising import analysis as an  # noqa: E402
from ising import exact  # noqa: E402

SER, FIG, RES = ROOT / "results" / "series", ROOT / "figures", ROOT / "results"
FIG.mkdir(exist_ok=True)
plt.rcParams.update({"figure.dpi": 110, "savefig.dpi": 160, "font.size": 10, "axes.spines.top": False,
                     "axes.spines.right": False, "legend.frameon": False})
CMAP = plt.get_cmap("viridis")
N_JACK = 30


def load():
    data = {}
    for f in sorted(SER.glob("wolff_L*.npz"), key=lambda p: int(p.stem.split("L")[1])):
        d = np.load(f)
        L = int(f.stem.split("L")[1])
        data[L] = {"T": d["T"], "e": d["e"].astype(float), "m": d["m"].astype(float)}
    return data


def color(i, n):
    return CMAP(0.1 + 0.8 * i / max(n - 1, 1))


# --------------------------------------------------------------------------- direct estimates
def direct_table(data):
    rows = {}
    for L, d in data.items():
        N = L * L
        out = {k: [] for k in ("e", "e_err", "am", "am_err", "chi", "chi_err", "c", "c_err", "u4", "u4_err")}
        for T, e, m in zip(d["T"], d["e"], d["m"]):
            out["e"].append(e.mean()); out["e_err"].append(an.blocking_error(e))
            am = np.abs(m)
            out["am"].append(am.mean()); out["am_err"].append(an.blocking_error(am))
            for key, fn, args in (("chi", lambda mm: an.susceptibility(mm, T, N), (m,)),
                                  ("c", lambda ee: an.specific_heat(ee, T, N), (e,)),
                                  ("u4", an.binder, (m,))):
                v, err = an.jackknife(fn, *args, n_blocks=N_JACK)
                out[key].append(v); out[key + "_err"].append(err)
        rows[L] = {k: np.array(v) for k, v in out.items()} | {"T": d["T"]}
    return rows


# --------------------------------------------------------------------------- reweighting
def reweighted_curves(d, L, T_grid, drop_block=None):
    """Observables on T_grid from single-histogram reweighting of the two simulations that bracket each
    temperature, blended linearly in T. Blending keeps the curves continuous where the source run changes
    (a lightweight stand-in for full multiple-histogram reweighting)."""
    N = L * L
    Ts = d["T"]
    keys = ("chi", "c", "u4", "abs_m", "e")
    out = {k: np.zeros(len(T_grid)) for k in keys}
    hi_idx = np.clip(np.searchsorted(Ts, T_grid), 1, len(Ts) - 1)
    lo_idx = hi_idx - 1
    w_lo = np.clip((Ts[hi_idx] - T_grid) / (Ts[hi_idx] - Ts[lo_idx]), 0.0, 1.0)
    for j in np.unique(np.concatenate([lo_idx, hi_idx])):
        e, m = d["e"][j], d["m"][j]
        if drop_block is not None:
            edges = np.linspace(0, len(e), N_JACK + 1).astype(int)
            keep = np.ones(len(e), bool); keep[edges[drop_block]: edges[drop_block + 1]] = False
            e, m = e[keep], m[keep]
        for idx_arr, weight in ((lo_idx, w_lo), (hi_idx, 1.0 - w_lo)):
            sel = (idx_arr == j) & (weight > 0)
            if sel.any():
                rw = an.reweight(e, m, Ts[j], T_grid[sel], N)
                for k in keys:
                    out[k][sel] += weight[sel] * rw[k]
    return out


def peak(T_grid, y):
    i = int(np.argmax(y))
    i = min(max(i, 1), len(y) - 2)
    # parabolic refinement around the grid maximum
    x0, x1, x2 = T_grid[i - 1: i + 2]
    y0, y1, y2 = y[i - 1: i + 2]
    denom = (x0 - x1) * (x0 - x2) * (x1 - x2)
    A = (x2 * (y1 - y0) + x1 * (y0 - y2) + x0 * (y2 - y1)) / denom
    B = (x2**2 * (y0 - y1) + x1**2 * (y2 - y0) + x0**2 * (y1 - y2)) / denom
    tp = -B / (2 * A) if A < 0 else T_grid[i]
    return float(tp), float(np.interp(tp, T_grid, y))


def peaks_with_errors(data, key):
    """Peak position and height of a reweighted observable, with jackknife errors."""
    res = {}
    for L, d in data.items():
        # small lattices peak well above T_c, so the search range widens as L shrinks
        lo, hi = (2.18, 2.30 + 3.0 / L) if key == "chi" else (2.12, 2.30 + 2.0 / L)
        T_grid = np.linspace(lo, hi, 1201)
        full = reweighted_curves(d, L, T_grid)[key]
        tp, yp = peak(T_grid, full)
        win = np.abs(T_grid - tp) < max(0.05, 0.5 / L)
        tg = T_grid[win]
        jk = np.array([peak(tg, reweighted_curves(d, L, tg, drop_block=k)[key]) for k in range(N_JACK)])
        err = np.sqrt((N_JACK - 1) / N_JACK * np.sum((jk - jk.mean(0)) ** 2, axis=0))
        res[L] = {"T_peak": tp, "T_peak_err": float(err[0]), "peak": yp, "peak_err": float(err[1])}
    return res


def binder_crossings(data):
    pairs = [(L, 2 * L) for L in data if 2 * L in data]
    out = []
    T_grid = np.linspace(2.2, 2.34, 1401)
    for a, b in pairs:
        ua = reweighted_curves(data[a], a, T_grid)["u4"]
        ub = reweighted_curves(data[b], b, T_grid)["u4"]
        diff = ua - ub
        idx = np.where(np.sign(diff[:-1]) != np.sign(diff[1:]))[0]
        if len(idx) == 0:
            continue
        # if statistical noise produces several sign changes, take the steepest (the genuine crossing)
        i = idx[np.argmax(np.abs(diff[idx + 1] - diff[idx]))]
        tc = brentq(lambda t: np.interp(t, T_grid, diff), T_grid[i], T_grid[i + 1])
        jk = []
        tg = T_grid[max(i - 120, 0): i + 121]
        for k in range(N_JACK):
            da = reweighted_curves(data[a], a, tg, drop_block=k)["u4"] - reweighted_curves(data[b], b, tg, drop_block=k)["u4"]
            s = np.where(np.sign(da[:-1]) != np.sign(da[1:]))[0]
            if len(s):
                j = s[np.argmin(np.abs(tg[s] - tc))]          # the crossing nearest the full-sample one
                jk.append(brentq(lambda t: np.interp(t, tg, da), tg[j], tg[j + 1]))
        jk = np.array(jk)
        err = float(np.sqrt((len(jk) - 1) / len(jk) * np.sum((jk - jk.mean()) ** 2))) if len(jk) > 2 else float("nan")
        out.append({"L": a, "L2": b, "T_cross": float(tc), "err": err, "U4_cross": float(np.interp(tc, T_grid, ua))})
    return out


def weighted_linfit(x, y, sy):
    w = 1 / sy**2
    A = np.vstack([x, np.ones_like(x)]).T
    cov = np.linalg.inv(A.T @ (A * w[:, None]))
    p = cov @ (A.T @ (w * y))
    chi2 = float(np.sum(w * (y - A @ p) ** 2))
    return p, np.sqrt(np.diag(cov)), chi2


def main():
    data = load()
    Ls = sorted(data)
    print("sizes:", Ls)
    tab = direct_table(data)
    chi_pk = peaks_with_errors(data, "chi")
    c_pk = peaks_with_errors(data, "c")
    cross = binder_crossings(data)
    summary = {"sizes": Ls, "exact": {"T_c": exact.T_C, "gamma_over_nu": 1.75, "beta_over_nu": 0.125, "nu": 1.0,
                                      "z_metropolis_literature": 2.17, "z_wolff_literature": "~0.25"}}

    # ---- gamma / nu from chi_max ~ L^(gamma/nu)
    fitL = np.array([L for L in Ls if L >= 16])
    y = np.log([chi_pk[L]["peak"] for L in fitL]); sy = np.array([chi_pk[L]["peak_err"] / chi_pk[L]["peak"] for L in fitL])
    (g_nu, a0), (g_nu_err, _), chi2_g = weighted_linfit(np.log(fitL), y, sy)

    # ---- T_peak(L) = T_c + a L^(-1/nu)
    tpk = np.array([chi_pk[L]["T_peak"] for L in fitL]); tpk_e = np.array([chi_pk[L]["T_peak_err"] for L in fitL])
    popt, pcov = curve_fit(lambda L, tc, a, nu: tc + a * L ** (-1 / nu), fitL, tpk, p0=[2.27, 1.0, 1.0], sigma=tpk_e,
                           absolute_sigma=True, maxfev=20000)
    tc_fit, nu_fit = popt[0], popt[2]
    tc_err, nu_err = np.sqrt(pcov[0, 0]), np.sqrt(pcov[2, 2])

    # ---- beta / nu from <|m|>(T_c) ~ L^(-beta/nu)
    i_c = [int(np.argmin(np.abs(tab[L]["T"] - exact.T_C))) for L in fitL]
    am = np.array([tab[L]["am"][i] for L, i in zip(fitL, i_c)]); am_e = np.array([tab[L]["am_err"][i] for L, i in zip(fitL, i_c)])
    (b_nu, _), (b_nu_err, _), chi2_b = weighted_linfit(np.log(fitL), np.log(am), am_e / am)

    # ---- specific heat: C_max = c0 + c1 ln L  (alpha = 0)
    cm = np.array([c_pk[L]["peak"] for L in Ls]); cm_e = np.array([c_pk[L]["peak_err"] for L in Ls])
    (c1, c0), (c1_err, _), chi2_c = weighted_linfit(np.log(Ls), cm, cm_e)

    # ---- dynamics
    dyn = np.load(RES / "dynamics.npz")
    zres = {}
    for algo in ("metropolis", "wolff"):
        sel = (dyn["algo"] == algo) & (dyn["L"] >= 16)
        Ld = dyn["L"][sel]
        n_meas = np.full(len(Ld), 100_000) if algo == "wolff" else np.where(Ld >= 48, 400_000, 200_000)
        for obs in ("tau_e", "tau_m"):
            tau = dyn[obs][sel]
            # Madras & Sokal (1988): var(tau)/tau^2 ~ 2(2M + 1)/N with summation window M ~ 6 tau
            rel = np.sqrt(2 * (2 * 6 * np.maximum(tau, 1) + 1) / n_meas)
            p, pe, c2 = weighted_linfit(np.log(Ld), np.log(tau), rel)
            zres[f"{algo}_{obs}"] = {"z": float(p[0]), "z_err": float(pe[0]), "chi2": c2, "ndf": int(sel.sum() - 2)}

    summary.update({
        "gamma_over_nu": {"value": float(g_nu), "error": float(g_nu_err), "chi2": chi2_g, "ndf": len(fitL) - 2},
        "beta_over_nu": {"value": float(-b_nu), "error": float(b_nu_err), "chi2": chi2_b, "ndf": len(fitL) - 2},
        "T_c_from_chi_peak_drift": {"value": float(tc_fit), "error": float(tc_err)},
        "nu_from_chi_peak_drift": {"value": float(nu_fit), "error": float(nu_err)},
        "binder_crossings": cross,
        # Ferdinand & Fisher (1969): C_max ~ (8/pi) K_c^2 ln L + const, K_c = 1/T_c = 0.4407
        "specific_heat_log_coefficient": {"value": float(c1), "error": float(c1_err), "chi2": chi2_c, "ndf": len(Ls) - 2,
                                          "exact_asymptotic": float(8 / np.pi / exact.T_C**2)},
        "chi_peaks": {str(L): v for L, v in chi_pk.items()},
        "dynamic_exponents": zres,
        "dynamics_table": [{"algo": str(a), "L": int(L), "tau_E_sweeps": float(te), "tau_absm_sweeps": float(tm)}
                           for a, L, te, tm in zip(dyn["algo"], dyn["L"], dyn["tau_e"], dyn["tau_m"])],
    })
    (RES / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    plot_thermo(tab, Ls)
    plot_binder(data, Ls, cross)
    plot_fss(Ls, fitL, chi_pk, c_pk, (g_nu, a0, g_nu_err), am, am_e, b_nu, b_nu_err, (c1, c0), tpk, tpk_e, popt, cross)
    plot_collapse(data, Ls)
    plot_dynamics(dyn, zres)
    print(json.dumps({k: v for k, v in summary.items() if k not in ("chi_peaks", "dynamics_table")}, indent=1))


# --------------------------------------------------------------------------- figures
def plot_thermo(tab, Ls):
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.6))
    T = np.linspace(1.5, 3.5, 400)
    for i, L in enumerate(Ls):
        t = tab[L]; c = color(i, len(Ls))
        axes[0, 0].errorbar(t["T"], t["e"], t["e_err"], fmt="o", ms=3, color=c, label=f"L = {L}")
        axes[0, 1].errorbar(t["T"], t["am"], t["am_err"], fmt="o", ms=3, color=c)
        axes[1, 0].errorbar(t["T"], t["chi"], t["chi_err"], fmt="o-", ms=3, lw=0.8, color=c)
        axes[1, 1].errorbar(t["T"], t["c"], t["c_err"], fmt="o-", ms=3, lw=0.8, color=c)
    axes[0, 0].plot(T, exact.energy_per_spin(T), "k-", lw=1.2, label="Onsager (L = ∞)")
    axes[0, 1].plot(T, exact.spontaneous_magnetisation(T), "k-", lw=1.2, label="Yang (L = ∞)")
    axes[0, 0].set_ylabel("energy per spin $e$"); axes[0, 1].set_ylabel(r"$\langle|m|\rangle$")
    axes[1, 0].set_ylabel(r"susceptibility $\chi$"); axes[1, 0].set_yscale("log")
    axes[1, 1].set_ylabel("specific heat $C$")
    for ax in axes.ravel():
        ax.axvline(exact.T_C, color="#9b2c2c", ls=":", lw=1)
        ax.set_xlabel("temperature $T$ [J/k$_B$]")
    axes[0, 0].legend(fontsize=8, ncol=2); axes[0, 1].legend(fontsize=8)
    fig.suptitle("2D Ising model: Wolff cluster Monte Carlo vs exact solution (dotted: exact $T_c$)")
    fig.tight_layout(); fig.savefig(FIG / "thermodynamics.png"); plt.close(fig)


def plot_binder(data, Ls, cross):
    T_grid = np.linspace(2.2, 2.34, 400)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.2))
    for i, L in enumerate(Ls):
        u = reweighted_curves(data[L], L, T_grid)["u4"]
        a1.plot(T_grid, u, color=color(i, len(Ls)), label=f"L = {L}")
    a1.axvline(exact.T_C, color="#9b2c2c", ls=":", lw=1, label="exact $T_c$")
    a1.set_xlabel("$T$"); a1.set_ylabel("Binder cumulant $U_4$"); a1.legend(fontsize=8)
    a1.set_title("Binder cumulants cross at $T_c$ (reweighted)")
    inv = [1 / c["L"] for c in cross]
    a2.errorbar(inv, [c["T_cross"] for c in cross], [c["err"] for c in cross], fmt="o", color="#2b6cb0")
    for c in cross:
        a2.annotate(f"({c['L']},{c['L2']})", (1 / c["L"], c["T_cross"]), xytext=(5, 4), textcoords="offset points", fontsize=8)
    a2.axhline(exact.T_C, color="#9b2c2c", ls=":", label=f"exact $T_c$ = {exact.T_C:.5f}")
    a2.set_xlabel("1 / L (smaller lattice of each pair)"); a2.set_ylabel(r"crossing temperature $T^*(L, 2L)$")
    a2.set_xlim(left=0); a2.legend()
    a2.set_title("Crossings converge to the exact $T_c$")
    fig.tight_layout(); fig.savefig(FIG / "binder_cumulant.png"); plt.close(fig)


def plot_fss(Ls, fitL, chi_pk, c_pk, gfit, am, am_e, b_nu, b_nu_err, cfit, tpk, tpk_e, popt, cross):
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.6))
    ax = axes[0, 0]
    Lall = np.array(Ls)
    ax.errorbar(Lall, [chi_pk[L]["peak"] for L in Ls], [chi_pk[L]["peak_err"] for L in Ls], fmt="o", color="#2b6cb0")
    xx = np.linspace(6, 110, 50)
    ax.plot(xx, np.exp(gfit[1]) * xx ** gfit[0], color="#c05621", label=fr"fit: $\gamma/\nu$ = {gfit[0]:.3f} ± {gfit[2]:.3f}")
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlabel("L"); ax.set_ylabel(r"$\chi_{max}$")
    ax.set_title(r"Susceptibility peak (exact $\gamma/\nu$ = 7/4)"); ax.legend()
    ax = axes[0, 1]
    ax.errorbar(fitL, am, am_e, fmt="o", color="#2b6cb0")
    ax.plot(xx, am[0] * (xx / fitL[0]) ** b_nu, color="#c05621", label=fr"fit: $\beta/\nu$ = {-b_nu:.4f} ± {b_nu_err:.4f}")
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlabel("L"); ax.set_ylabel(r"$\langle|m|\rangle$ at $T_c$")
    ax.set_title(r"Magnetisation at $T_c$ (exact $\beta/\nu$ = 1/8)"); ax.legend()
    ax = axes[1, 0]
    ax.errorbar(np.log(Lall), [c_pk[L]["peak"] for L in Ls], [c_pk[L]["peak_err"] for L in Ls], fmt="o", color="#2b6cb0")
    lx = np.linspace(np.log(6), np.log(110), 50)
    ax.plot(lx, cfit[1] + cfit[0] * lx, color="#c05621", label=fr"$C_{{max}}$ = {cfit[1]:.2f} + {cfit[0]:.3f} ln L")
    ax.set_xlabel("ln L"); ax.set_ylabel(r"$C_{max}$"); ax.legend()
    ax.set_title(r"Specific heat grows like ln L ($\alpha$ = 0)")
    ax = axes[1, 1]
    ax.errorbar(fitL ** -1.0, tpk, tpk_e, fmt="o", color="#2b6cb0", label=r"$T$ of $\chi_{max}$")
    lg = np.linspace(12, 400, 100)
    ax.plot(1 / lg, popt[0] + popt[1] * lg ** (-1 / popt[2]), color="#c05621",
            label=fr"$T_c + aL^{{-1/\nu}}$: $T_c$ = {popt[0]:.4f}, $\nu$ = {popt[2]:.2f}")
    ax.axhline(exact.T_C, color="#9b2c2c", ls=":", lw=1, label="exact $T_c$")
    ax.set_xlabel("1 / L"); ax.set_ylabel("pseudo-critical temperature"); ax.set_xlim(left=0); ax.legend(fontsize=8)
    ax.set_title("Shift of the pseudo-critical point")
    fig.tight_layout(); fig.savefig(FIG / "finite_size_scaling.png"); plt.close(fig)


def plot_collapse(data, Ls):
    T_grid = np.linspace(2.12, 2.45, 500)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.2))
    for i, L in enumerate(Ls):
        rw = reweighted_curves(data[L], L, T_grid)
        x = (T_grid - exact.T_C) / exact.T_C * L ** (1 / exact.NU)
        a1.plot(T_grid, rw["chi"], color=color(i, len(Ls)), label=f"L = {L}")
        a2.plot(x, rw["chi"] * L ** (-exact.GAMMA / exact.NU), color=color(i, len(Ls)), label=f"L = {L}")
    a1.set_yscale("log"); a1.set_xlabel("$T$"); a1.set_ylabel(r"$\chi$"); a1.legend(fontsize=8)
    a1.set_title("Raw susceptibility")
    a2.set_xlabel(r"$t\,L^{1/\nu}$,  $t = (T - T_c)/T_c$"); a2.set_ylabel(r"$\chi\,L^{-\gamma/\nu}$")
    a2.set_xlim(-6, 8)
    a2.set_title(r"Data collapse with exact exponents ($\nu$ = 1, $\gamma$ = 7/4)")
    fig.tight_layout(); fig.savefig(FIG / "data_collapse.png"); plt.close(fig)


def plot_dynamics(dyn, zres):
    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    for algo, col, mk in (("metropolis", "#c05621", "o"), ("wolff", "#2b6cb0", "s")):
        sel = dyn["algo"] == algo
        L = dyn["L"][sel]; tau = dyn["tau_m"][sel]
        z = zres[f"{algo}_tau_m"]
        ax.plot(L, tau, mk, color=col, label=fr"{algo.capitalize()}: $z$ = {z['z']:.2f} ± {z['z_err']:.2f}")
        Lf = L[L >= 16]
        ax.plot(Lf, tau[L >= 16][0] * (Lf / Lf[0]) ** z["z"], "-", color=col, lw=1)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("L"); ax.set_ylabel(r"$\tau_{int}$ of $|m|$ at $T_c$ [sweeps]")
    ax.set_title(r"Critical slowing down: $\tau \propto L^z$")
    ax.legend()
    fig.tight_layout(); fig.savefig(FIG / "critical_slowing_down.png"); plt.close(fig)


if __name__ == "__main__":
    main()
