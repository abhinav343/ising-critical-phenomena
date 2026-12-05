"""Generate all Monte Carlo time series (parallel over lattice size and temperature).

* Equilibrium study (Wolff): L = 8 ... 96 over a coarse 1.6-3.4 grid and a fine grid around T_c.
  Between measurements we flip ~one lattice-sweep worth of spins (N / <|C|> clusters).
* Dynamics study at T_c: Metropolis and Wolff time series, one measurement per sweep, to measure the
  integrated autocorrelation time and the dynamic critical exponent z.

Usage:  python scripts/run_simulations.py [--meas 20000] [--workers 6]
Outputs: results/series/*.npz (time series; not committed, ~100 MB) and results/dynamics.npz
"""
from __future__ import annotations

import argparse
import os
import sys
import time
import zlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ising import analysis, mc  # noqa: E402
from ising.exact import T_C  # noqa: E402

OUT = ROOT / "results" / "series"
SIZES = [8, 16, 24, 32, 48, 64, 96]
DYN_SIZES = [8, 12, 16, 24, 32, 48, 64]
T_COARSE = np.round(np.linspace(1.6, 3.4, 19), 4)
T_FINE = np.round(np.arange(2.16, 2.40, 0.02), 4)
TEMPS = np.unique(np.concatenate([T_COARSE, T_FINE, [round(T_C, 6)]]))


def equilibrium_task(args):
    L, T, n_meas = args
    mc.seed(zlib.crc32(f"eq{L}-{T}".encode()))
    beta = 1.0 / T
    c = mc.mean_cluster_size(L, beta, 2000, s=zlib.crc32(f"c{L}-{T}".encode()))
    per = max(1, int(round(L * L / c)))
    spins = np.ones((L, L), dtype=np.int64) if T < T_C else mc.random_lattice(L, np.random.default_rng(L))
    e, m, csize = mc.run_wolff(spins, beta, 200 * per, n_meas, per)
    return L, T, e.astype(np.float32), m.astype(np.float32), csize, per


def dynamics_task(args):
    algo, L, n = args
    mc.seed(zlib.crc32(f"dyn{algo}{L}".encode()))
    beta = 1.0 / T_C
    spins = mc.random_lattice(L, np.random.default_rng(L + 1))
    t0 = time.time()
    if algo == "metropolis":
        e, m = mc.run_metropolis(spins, beta, 20 * L * L, n, 1)
        sweeps_per_meas = 1.0
    else:
        c = mc.mean_cluster_size(L, beta, 4000)
        per = max(1, int(round(L * L / c)))
        e, m, csize = mc.run_wolff(spins, beta, 1000, n, per)
        sweeps_per_meas = per * csize / (L * L)
    return algo, L, analysis.tau_int(e) * sweeps_per_meas, analysis.tau_int(np.abs(m)) * sweeps_per_meas, \
        sweeps_per_meas, time.time() - t0


def main(n_meas: int, workers: int):
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    tasks = [(L, float(T), n_meas) for L in SIZES[::-1] for T in TEMPS]
    print(f"{len(tasks)} equilibrium runs ({len(SIZES)} sizes x {len(TEMPS)} temperatures)", flush=True)
    store = {L: {} for L in SIZES}
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for k, (L, T, e, m, csize, per) in enumerate(ex.map(equilibrium_task, tasks)):
            store[L][T] = (e, m, csize, per)
            if (k + 1) % 30 == 0:
                print(f"  {k + 1}/{len(tasks)} ({time.time() - t0:.0f}s)", flush=True)
    for L, d in store.items():
        Ts = np.array(sorted(d))
        np.savez_compressed(OUT / f"wolff_L{L}.npz", T=Ts, e=np.stack([d[T][0] for T in Ts]),
                            m=np.stack([d[T][1] for T in Ts]), cluster=np.array([d[T][2] for T in Ts]),
                            clusters_per_meas=np.array([d[T][3] for T in Ts]))

    dyn = [("metropolis", L, 400_000 if L >= 48 else 200_000) for L in DYN_SIZES] + \
          [("wolff", L, 100_000) for L in DYN_SIZES]
    rows = []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for algo, L, tau_e, tau_m, spm, dt in ex.map(dynamics_task, dyn):
            rows.append((algo, L, tau_e, tau_m, spm))
            print(f"  {algo:10s} L={L:3d}  tau_E={tau_e:9.2f}  tau_|m|={tau_m:9.2f} sweeps  ({dt:.0f}s)", flush=True)
    np.savez(ROOT / "results" / "dynamics.npz", algo=np.array([r[0] for r in rows]), L=np.array([r[1] for r in rows]),
             tau_e=np.array([r[2] for r in rows]), tau_m=np.array([r[3] for r in rows]))
    print(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    ap = argparse.ArgumentParser()
    ap.add_argument("--meas", type=int, default=20000)
    ap.add_argument("--workers", type=int, default=3)
    a = ap.parse_args()
    main(a.meas, a.workers)
