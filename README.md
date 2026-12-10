# Critical phenomena in the 2D Ising model

![tests](https://github.com/abhinav343/ising-critical-phenomena/actions/workflows/tests.yml/badge.svg)

Monte Carlo study of the ferromagnetic phase transition of the 2D Ising model, from algorithms to
critical exponents, checked at every step against **Onsager's exact solution**:

* **Metropolis** (checkerboard) and **Wolff cluster** algorithms, compiled with numba;
* honest error bars for correlated data: **integrated autocorrelation times**, **blocking** and
  **jackknife** analysis;
* **histogram reweighting** (Ferrenberg–Swendsen) for smooth curves between simulated temperatures;
* **finite-size scaling** on L = 8 … 96 lattices: T<sub>c</sub> from Binder-cumulant crossings and from
  the drift of the susceptibility peak; γ/ν, β/ν and ν; the logarithmic specific heat (α = 0); a data
  collapse;
* **critical slowing down**: the dynamic exponent z for local versus cluster updates.

![Thermodynamics](figures/thermodynamics.png)

## Key results

| Quantity | Monte Carlo (this work) | Exact / literature |
|---|---|---|
| T<sub>c</sub> from Binder crossing, L = 48 & 96 | **2.2703 ± 0.0009** | 2.26919 (Onsager) |
| T<sub>c</sub> from the susceptibility-peak drift, T*(L) = T<sub>c</sub> + aL<sup>−1/ν</sup> | 2.2728 ± 0.0031 | 2.26919 |
| γ/ν from χ<sub>max</sub> ∝ L<sup>γ/ν</sup> (L ≥ 16) | **1.761 ± 0.005** (χ² = 2.9 / 4) | 7/4 = 1.75 |
| β/ν from ⟨\|m\|⟩(T<sub>c</sub>) ∝ L<sup>−β/ν</sup> | **0.1277 ± 0.0021** | 1/8 = 0.125 |
| ν from the peak drift | 0.90 ± 0.06 | 1 |
| Specific heat C<sub>max</sub> = c₀ + c₁ ln L | c₁ = 0.505 ± 0.010 (χ² = 4.8 / 5) | ln L growth, α = 0; asymptotic c₁ = 0.4945 |
| Dynamic exponent z, Metropolis (τ<sub>int</sub> of \|m\|) | **2.16 ± 0.06** | ≈ 2.17 (Nightingale & Blöte 1996) |
| Dynamic exponent z, Wolff (τ in sweeps; \|m\| / E) | 0.14 ± 0.02 / 0.30 ± 0.02 | ≈ 0.25 |
| τ<sub>int</sub> of \|m\| at T<sub>c</sub>, L = 64: Metropolis vs Wolff | 218 vs 1.6 sweeps | |

* All exponents agree with the exact 2D-Ising values to within about 2σ. The small residual offsets
  in γ/ν and ν are consistent with corrections to scaling, which these fits do not model.
* Binder crossings of successive (L, 2L) pairs converge to the exact T<sub>c</sub>, and the
  crossing value U₄* ≈ 0.61 agrees with the known universal value of 0.6107.
* With the exact exponents, susceptibility curves for L = 8 … 96 **collapse onto a single universal
  scaling function**.
* **Cluster algorithms beat critical slowing down.** At T<sub>c</sub> on a 64 × 64 lattice, Metropolis
  has τ<sub>int</sub> ≈ 218 sweeps for the magnetisation against ≈ 1.6 for Wolff. An effectively independent
  sample costs 2τ<sub>int</sub>: about 440 sweeps against about 3.

The equilibrium study used 7 lattice sizes × 30 temperatures × 20,000 Wolff measurements (each
separated by about one lattice sweep of cluster flips). The dynamics study used 2–4 × 10⁵
Metropolis sweeps per size.

## How it works

* `ising/mc.py`: checkerboard Metropolis sweeps with precomputed acceptance probabilities, and Wolff
  single-cluster updates with an explicit stack. Everything is numba-compiled, so a 64 × 64
  Metropolis sweep takes about 20 µs.
* `ising/analysis.py`: τ<sub>int</sub> with Sokal's automatic window; blocking errors; block-jackknife for
  non-linear estimators (χ, C, U₄); single-histogram reweighting.
* `ising/exact.py`: Onsager's energy (elliptic integral), Yang's spontaneous magnetisation, the exact
  T<sub>c</sub> = 2/ln(1 + √2) and the 2D-Ising exponents.
* `scripts/run_analysis.py`: curves between simulated temperatures blend the single-histogram
  reweightings of the two bracketing runs, which keeps them continuous. Peaks are refined
  parabolically, and every fitted quantity carries a jackknife error that propagates into the
  scaling fits.

**Validation.** On a 4 × 4 lattice both algorithms, and the reweighting, are checked against exact
enumeration of all 2¹⁶ states. On a 48 × 48 lattice the energy matches Onsager's solution away from
T<sub>c</sub>.

## Figures

| | |
|---|---|
| ![](figures/binder_cumulant.png) | ![](figures/data_collapse.png) |
| ![](figures/finite_size_scaling.png) | ![](figures/critical_slowing_down.png) |

## Reproduce

```bash
pip install -r requirements-dev.txt
pytest -q
python scripts/run_simulations.py --workers 6     # ~30 min on 6 cores; writes results/series/
python scripts/run_analysis.py
```

## References

Onsager, Phys. Rev. 65, 117 (1944) · Yang, Phys. Rev. 85, 808 (1952) · Wolff, PRL 62, 361 (1989) ·
Ferrenberg & Swendsen, PRL 61, 2635 (1988) · Ferdinand & Fisher, Phys. Rev. 185, 832 (1969) ·
Binder, Z. Phys. B 43, 119 (1981) · Sokal, *Monte Carlo Methods in Statistical Mechanics*, NATO ASI Series, 131 (1997) ·
Flyvbjerg & Petersen, J. Chem. Phys. 91, 461 (1989) · Newman & Barkema, *Monte Carlo Methods in
Statistical Physics* (OUP, 1999) · Nightingale & Blöte, PRL 76, 4548 (1996)

---
Abhinav Gupta · MIT licence
