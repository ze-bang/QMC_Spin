# SSE for transverse-field Ising models (`SseIsing`, `qmc-tfim`)

Code: `core/include/qmc/sse_ising.hpp`, `core/src/sse_ising.cpp`, `apps/qmc_tfim.cpp`; Python `qmc_suite.run_tfim`,
`qmc_suite.tfim` (model builders, exact references, in-process driver, disorder average). Tests:
`tests/python/test_tfim.py`.

## Model
Any `Model` with `zz`, `hz` and `hx` terms only (any lattice, any signs). `hop` and `loop` terms are refused: J± needs
off-diagonal two-site vertices (directed loops, docs/sse_xxz.md), which this engine does not have. Every `hx` sign is
a gauge choice (rotation by π about z on that site), so every such model is sign-free; the engine uses |λ_i| and
reports ⟨S^x_i⟩ with the physical sign. Pyrochlore helper (energies in any unit, e.g. K with k_B = 1):

    H = Jzz Σ_<ij> S^z_i S^z_j − h Σ_i (n·z_i) S^z_i − Σ_i Δ_i S^x_i      (hx amplitude λ_i = Δ_i / 2)

`pyrochlore_rtfim(cluster, Jzz, h, field, delta)`; local axes `pyrochlore_local_z` (conventions.md): a [111] field has
n·z = 1, −1/3, −1/3, −1/3. Random transverse fields: `draw_disorder(spec, N, disorder_seed, realization)`
(half-Lorentzian with cut-off, Gaussian, box, delta), stream `Rng(disorder_seed, realization)`, identical in C++ and
Python; `qmc tfim-average` averages runs over realizations (quoted error = realization scatter).

Further-neighbour Ising couplings (pyrochlore only; options `J2`, `J3a`, `J3b` of `qmc-tfim`, default 0), all
S^z_i S^z_j along the local axes, added to H as Σ over each bond class:

| coupling | bonds (r_nn = nearest-neighbour distance) | per site |
|---|---|---|
| `J2` | shell 2, distance √3 r_nn, partners on the other three sublattices (4 on each) | 12 |
| `J3a` | shell 3, distance 2 r_nn, a site at the midpoint: straight on along a chain of bonds | 6 |
| `J3b` | shell 3, distance 2 r_nn, no site at the midpoint: across a hexagon | 6 |

Shell-3 partners are on the site's own sublattice. Bonds come from `pyrochlore_further_bonds(cluster, kind)`, each
(pair, periodic image) once like `Cluster.bonds`: on the 16-site cube (`pyrochlore:L=1`) a partner can be the same
site by two images, so a pair then carries the coupling once per image, and every J3a pair is also a J3b pair, with two
images in each class (EJ3b/J3b = EJ3a/J3a there: only J3a + J3b matters on that cluster); from L = 2
up every bond is a distinct pair. `pyrochlore_rtfim(..., J2=, J3a=, J3b=)` adds a zz term per nonzero coupling, and
`pyrochlore_rtfim_measure(cluster, field, J2=, J3a=, J3b=)` (same values) adds the bond classes `J2`, `J3a`, `J3b`, so
thermo.csv gains `EJ2`, `EJ3a`, `EJ3b` (per tetrahedron, like Eapex and Ekag). Each further bond is its own two-site
plaquette; a coupling that is 0 adds no term, no class and no plaquette, so such runs are the same as without the
option. With all Δ_i = 0 the run is classical Ising Monte Carlo (line updates flip whole world lines). Hand counts
per site: all-in-all-out E/N = ¾ (Jzz + 2 J2 + J3a + J3b); the q = 0 two-in-two-out state (sublattices 0, 1 up, 2, 3
down) E/N = −Jzz/4 − J2/2 + ¾ (J3a + J3b).

## Representation and updates
- Operators: diagonal plaquettes p (default: the pyrochlore tetrahedra; elsewhere one per zz bond) with weight
  W_p(σ) = C_p − E_p(σ), where E_p holds the zz bonds inside p and an equal share of each hz term of its sites and
  C_p = max E_p (+ eps); site constants and site flips, both with weight |λ_i|. H = −Σ(ops) + shift.
- Diagonal update: alias table over all diagonal operators (O(1) per slot). The cutoff grows with hysteresis.
- Line update: every world-line segment between two site operators (and every world line without one) is flipped
  with Metropolis on the product of plaquette weight ratios; the two end operators swap constant ↔ flip.
- Cluster update (Sandvik-type multi-branch): clusters end at site operators. A plaquette vertex links all its legs,
  or, for 4-site plaquettes with `tet_pairs=1` (default), its sites in two pairs: in a 2-up-2-down vertex each up site
  with a down site (2 ways, ½ each), in 3-1 and 1-3 the minority site with one of the other three (⅓ each), 4-0 all
  linked. The pairing probabilities depend only on these classes, which no pair flip changes, so every cluster flip
  can be accepted by heat bath R/(1+R) on the plaquette weight ratio R (R = 1 without a longitudinal field). The rule
  is valid for any table; it only makes spin-ice clusters smaller. Tested bias-free against exact diagonalization
  (tests, and 2 × 64 seeds on a tetrahedron in a field).
- Replica exchange (`pt=1`): neighbouring temperatures swap configurations with probability min(1, (β_b/β_a)^(n_a−n_b)).
  The operator count n carries Poisson noise ~√n from the constant parts of the weights, so a swap needs
  Δβ/β ≲ 1/√⟨n⟩: at n ≈ 25 000 that is ~0.6% steps, far denser than a practical ladder. Swaps
  then are rare (pt.csv shows the rates). `anneal=1` instead thermalizes the ladder from the highest T down, each
  temperature starting from the one above.

## Estimators (per temperature; thermo.csv has mean and error of each)
| name | definition |
|---|---|
| E | ⟨H⟩/N from the time-averaged diagonal energy plus −n_flip/β (lower variance) |
| En | ⟨H⟩/N = (−⟨n⟩/β + shift)/N (plain SSE; same mean, a self-check) |
| C | (⟨n²⟩ − ⟨n⟩² − ⟨n⟩)/N, jackknife over every bin in ≤ 32 blocks (`qmc/jackknife.hpp`). Exact, but very noisy below ~0.3 Jzz: use thermo_fd.csv there |
| M | (1/mnorm) Σ_i mw_i ⟨S^z_i⟩; pyrochlore: (4/N) Σ (n·z_i) S^z_i, per tetrahedron (saturation 1, kagome ice 2/3) |
| dMdT | −β(⟨M n⟩ − ⟨M⟩⟨n⟩) = cov(M, H)/T², jackknife as C; noisy at low T like C |
| E\<class\> | Σ J⟨S^z S^z⟩ over a bond class / cnorm; pyrochlore: Eapex (bonds touching sublattice 0), Ekag, per tetrahedron (N/2) |
| Sz\<g\> | ⟨S^z⟩ per site of group g (pyrochlore: sublattice 0-3) |
| Sx\<g\> | ⟨S^x_i⟩ averaged over g, from flip counts weighted 1/(2βλ_i). Unbiased, but heavy-tailed when some Δ_i ≪ T |
| Ex\<g\> | −Σ_{i∈g} Δ_i⟨S^x_i⟩ / N_g (flip counts / βN_g): the robust transverse energy of the group |
| Ex | −Σ Δ_i⟨S^x_i⟩ / N |
thermo_fd.csv: C and dM/dT by finite differences of E and M between neighbouring temperatures (low noise; bias
O(ΔT²); errors assume independent slots). Diagonal quantities are averaged over all n propagated states.

## Frozen-site diagnostic
`qmc-tfim` reports, per temperature, the sites that never had a flip operator and never changed state during the
measurement: every measured configuration has them in one classical state. thermo.csv flags `frozen:<count>`, pt.csv
column `frozen_sites`, `frozen.csv` one row per frozen site (slot, T, site, Δ_i, S^z). `tfim.read_thermo` returns them
(`frozen_sites`, `frozen`), `tfim.disorder_average` sums `frozen_sites` over realizations. It draws no random numbers.
A frozen site is not an error in itself (a classical spin pinned by a strong field is frozen in its ground state,
correctly), but its thermal average is a single state that the in-run errors cannot see: compare seeds, or anneal.

## Known limits
- **Nearly classical sites freeze at low T in the interacting regime.** A site with Δ_i ≪ T has almost no site
  operators; its world line can only flip whole, against a neighbourhood that has adapted to it, and the tetrahedron
  clusters that could move it are large. In a 1024-site pyrochlore with half-Lorentzian Δ_i at T ≈ 0.02 Jzz, one site
  with Δ_i ~ 10⁻⁴ Jzz sat in opposite states in different seeds for a whole run of 2.5·10⁴ sweeps, which moved M by one
  spin's share ((4/N)(1/3)), 35 times the in-run error. Saturating fields remove it. At such temperatures use several
  seeds and their scatter as the error, check the `frozen:` flags, and compare with annealed runs (`anneal=1`).
  Annealing made the seeds agree at some fields but not at all. Sites with Δ_i ≪ T carry the low-T Schottky part of
  C and dM/dT, so these two are the most exposed.
- The in-run errors are honest where nothing freezes (free spins at 432 sites, 20 realizations × 16 seeds: seed
  scatter / quoted error 0.95–1.03, no bias). They come from ~39 blocks, so a z-score against an exact value is
  Student-t-like (E[z²] ≈ 1.06), not normal: compare with t, or use the seed scatter. In two large free-spin tests
  E's mean z² came out ≈ 1.4 without a bias that further runs could find; for quoted results use the seed scatter over
  ≥ 4 seeds.
- Replica exchange is ineffective at large operator numbers (above): use `anneal=1` instead.
- The fluctuation estimators C and dM/dT are noisy below ~0.3 Jzz; `thermo_fd.csv` has finite-difference versions.
- No J± (see Model).
