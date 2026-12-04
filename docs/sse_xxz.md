# Directed-loop SSE for U(1) spin-1/2 models

Engine `SseXxz` (`core/include/qmc/sse_xxz.hpp`, `core/src/sse_xxz.cpp`), program `qmc-sse` (`apps/qmc_sse.cpp`),
Python `qmc_suite.run_sse` (runs the program) and `qmc_suite.sse.simulate` (in process), exact references
`qmc_suite.exact`. It shares the operator-string core (`qmc/sse_core.hpp`: alias proposal, diagonal update, adaptive
cutoff) with the transverse-field Ising engine `SseIsing` (docs/sse_ising.md); the two differ only in their operators
and their off-diagonal update family.

## Scope
Terms `zz`, `hz`, `hop` of `qmc_suite.Model` on any lattice, sign-free after the model's gauge (t g_i g_j >= 0 for
every hop). `find_gauge(model)` finds the gauge of any unfrustrated sign pattern (bipartite antiferromagnets: the
Marshall sublattice signs). A model with frustrated hop signs (triangular or kagome antiferromagnets) is refused with
the offending terms; `hx` (transverse field: use the worm, or `SseIsing` for zz/hz/hx models), `loop` terms and
constrained Hilbert spaces are refused, never dropped.

## Representation
- One bond operator per (zz, hop) object pair on the same two sites; objects on the same pair with different
  images stay separate bonds (each keeps its displacement, so windings are right on small clusters).
- H = shift − Σ_b H_b, H_b = (C_b − E_b) + t'_b (S⁺_i S⁻_j + h.c.), E_b = J S^z_i S^z_j + (h_i/z_i) S^z_i +
  (h_j/z_j) S^z_j, t'_b = t_b g_i g_j, z_i = number of bonds of site i, C_b = max E_b + ε_b,
  shift = Σ_b C_b + constant. ⟨n⟩ = β(shift − E).
- Vertex legs 0, 1 below (sites i, j), 2, 3 above. Every (vertex, entrance) belongs to a linked set of three
  vertices; its symmetric solution with the least bounce is max(0, w1 − w2 − w3) on the largest weight.

## Choice of ε
`eps=auto` (the default) picks, per bond type, the smallest ε ≥ 0.1 (spread of the diagonal energies + t) that
minimises the summed bounce weight of the linked sets, then raises ε until no (vertex, entrance) bounces with
probability above 0.25 (at most 4 (spread + t)). Both rules guard against failures found while building the engine:
1. **ε = 0 is not ergodic on graphs with odd cycles.** With ε = 0 the highest-energy diagonal vertex (parallel spins
   for an antiferromagnetic zz) has weight 0. On a single tetrahedron (J = 1, t = 0.5, T = 1) ⟨n⟩ came out 37σ below
   exact; a triangle 9σ; the 8-site pyrochlore cluster's (n, M_z) histogram had χ²/dof = 3.4. Any ε > 0 (even
   0.001) restores the exact distribution. Bipartite lattices are fine at ε = 0, but the floor applies everywhere.
   Regression test: `test_exact_histogram[tet_trap]`.
2. **In the spin-ice regime a small ε makes the Green's function estimator heavy-tailed.** For the pyrochlore at
   J± = 0.04 Jzz the bounce weight of the antiparallel vertex is Jzz/2 − J±, independent of ε, so rule 1 alone stays
   at the floor (ε = 0.054), where the bounce probability is 0.83, loops are rarely but very long, and single-sweep
   G samples reach 10⁴ times their median (8 sites, T = 0.1: the 2-million-sweep mean is exact, but 200 000-sweep
   runs sat 5–13σ low with in-run errors; at 16 sites, T = 0.05, the energy did not even equilibrate). Raising ε to
   ~1–2 Jzz cut the G error per CPU second by 3–7× (16 sites, T = 0.01–0.2). The 0.25 bounce target gives
   ε = 1.34 Jzz at J± = 0.04 Jzz (test `test_vertex_eps_rule_known_cases`).
An explicit `eps=<value>` is honoured (an expert setting; ε = 0 on non-bipartite lattices reproduces trap 1).

## Loops and the cutoff
The number of loops per sweep is adapted during thermalization and frozen when measuring starts (`loops.csv` gives
the frozen value). The target is 2n vertex visits per sweep on average: nloops = 2/φ, where φ is the mean number of
visits per loop per operator, estimated as a ratio of discounted sums over the thermalization so far (at adapting
sweep s the sums keep a factor 1 − 2/s, so sweep j counts with weight ≈ (j/s)² and the newest third dominates;
`LoopAdapt` in `qmc/sse_xxz.hpp`). A sweep with a long loop lowers nloops at once; nloops rises by at most a factor
2 (+1) per sweep; a loop phase stopped by the hang guard counts with the visits it made. Any value gives correct
averages: nloops sets the time per sweep and the autocorrelation time, not the expectation values.

Builds up to 0.1.0 set nloops after every thermalization sweep halfway to the value that would have given that
sweep's own visits 2n. That rule follows the typical sweep, not the mean, and it can lower nloops by at most a factor
2 per sweep while it can raise it without bound. With heavy-tailed loop lengths (in the spin-ice regime, rare loops of
many n visits among short ones) it settled where most sweeps visit about 2n and the rare long loops make the mean cost
per sweep many times that, so a long thermalization ran several times slower per sweep than a short one; its frozen
value also varied widely between seeds (Heisenberg square L = 16 at T = 0.1: median 9 over 192 seeds, but 36, 51 and
78 for three of them), so equal runs took unequal times (docs/parallel.md). The new rule changes the random-number
path at a fixed seed, so runs of earlier builds are not reproduced bit for bit.

`QMC_SSE_PROGRESS=<k>` (environment) makes `qmc-sse` print, every k sweeps, one line per temperature on stderr: n,
nloops, the visits of the last loop phase, the mean and largest visits per loop phase, and the loop lengths of those
k sweeps in log2 bins (`b:loops:visits`, bin b holding lengths 2^b to 2^(b+1) − 1), and the mean seconds per sweep
of each phase over those k sweeps (`t_diag` diagonal update with the vertex list and links, `t_grow` cutoff growth,
`t_link` closing the periodic links, `t_same` 0 since the same-link term of G is summed while linking, `t_loop`
directed loops, `t_back` G sample and write-back, `t_meas` measurement). It changes no output file.
Thermalization writes a checkpoint every `ckpt_every` × `bin` sweeps (with the adaptation state), so a run stopped by
a time limit before measuring resumes with `resume=1` instead of starting over.
The cutoff grows as in `SseIsing`. `presize()` (used by `qmc-sse`) sizes the empty string for the target temperature
before the first sweep: starting from a short string, the cutoff grows over ~20 sweeps in which the system is
effectively hot, which melts an ice start. A loop phase longer than 10⁴ (4n + 100) visits is undone and
flagged `loop-aborts`; this is a hang guard only, because discarding long loops biases G (a cap of 100 (4n + 100)
cost G 5% in the ice regime).

## Estimators (per site unless stated)
- `E`: time-averaged diagonal energy + off-diagonal −n_od/β; `En`: shift − n/β (same mean, larger variance).
- `C = (⟨n²⟩ − ⟨n⟩² − ⟨n⟩)/N` (in `thermo.csv`: jackknife over every bin in ≤ 32 blocks, `qmc/jackknife.hpp`).
- `M`, `M2`: χ_u = β(⟨M2⟩ − N⟨M⟩²) (S^z_tot is conserved along the string), jackknife as C.
- `Ss` = M_s²/N and `chis` = (β/(n(n+1)))[(Σ_p M_s(p))² + Σ_p M_s(p)²]/N (Kubo) for the staggering of
  `xxz_measure` (chain/square: (−1)^(cell sum), honeycomb: sublattice). No ⟨M_s⟩² is subtracted (zero by symmetry).
- `rhos` = ⟨|D|²⟩/(d β N), D = the summed displacements of the up spins moved by off-diagonal operators (equal to
  Σ_a ∂²F/∂A_a²/(d N) under a uniform twist A); `W2` = Σ_a W_a², W = integer windings in superlattice units.
- `Czz<a>_<b>` = (1/N) Σ_{i∈a, j∈b} ⟨S^z_i S^z_j⟩; class-resolved ⟨S^z_i S^z_j⟩ in `corr.csv`.
- Transverse Green's functions `G<a>_<b>` = (1/N) Σ_{i∈a, j∈b} G_ij, G_ij = ∫₀^β dτ ⟨S⁺_i(τ)S⁻_j + S⁻_i(τ)S⁺_j⟩,
  `chix` = (1/4N) Σ_ij G_ij; for the pyrochlore `Gs` = ¼ Σ_a G_aa, `Gc` = (1/12) Σ_{a≠b} G_ab, `chiE` = 4Gs + 12Gc,
  `chi111` = (4/3)(Gs − Gc); class-resolved G_ij in `corr.csv`.

## Green's function estimator (derivation)
SSE configurations of n operators are the interaction picture with H₀ = shift: given the operator order, the n
operator times are uniform order statistics on [0, β), and the n + 1 gaps between consecutive operators (the first
and the last one counted as in a linear sequence) are exchangeable with E[S_k] = β/(n+1),
E[S_k S_l] = β²/((n+1)(n+2)) (k ≠ l), E[S_k²] = 2β²/((n+1)(n+2)).

An open directed loop is the configuration with an S^± inserted on the tail link l_t (site i) and its partner on the
head link l_h (site j). A link between consecutive operators on one site at sequence positions a < b covers the gaps
a+1 … b, g = b − a of them (the wrap link n − a + b + 1). Integrating the two insertion times over their links gives
the extended weight W_n-seq · E[L_t L_h] = W_n-seq · β² (g_t g_h + c_th)/((n+1)(n+2)), with c_th the number of gaps
the two links share; summed over all such configurations this is Z β ∫₀^β dτ ⟨S⁺_i(τ)S⁻_j + S⁻_i(τ)S⁺_j⟩.

The loop starts at one of the 4n legs uniformly, and the head moves by the directed-loop probabilities, which obey
W(s)P(x|e,s) = W(s′)P(e|x,s′). Global balance of the joint chain (closed configurations, and open states = leg spins +
head entrance leg) then holds with π(open) = W/(4n) relative to π(closed) = W: the head's moves balance by the
directed-loop equations, and creation (choosing e₀ and the first step) balances closing (the head reaching the tail
link from either side) exactly when the open weight carries 1/(4n). Every physical open configuration appears as two
open states (the head about to enter either end of its link), so per loop

  G_ij = (2nβ/((n+1)(n+2))) ⟨Σ_{visits, tail on i, head on j} g_i g_j (g_t g_h + c_th)⟩
         + δ_ij (β/((n+1)(n+2))) Σ_{links l of i} g_l (g_l + 1),

where g_i g_j are the gauge signs (the physical S⁺_i S⁻_j is g_i g_j times the gauged one) and the last term is the
two insertions on the same link (never visited: that closes the loop), E[L²] = β² g(g+1)/((n+1)(n+2)); a site with
no operator has one link with g = n + 1, giving G_ii = β, the free-spin value. Tests: `tests/python/test_sse_xxz.py`
(class-resolved G_ij of a 6-site ring and every sublattice G of the 8-site pyrochlore against Lehmann sums).

## Limits found so far
- Spin-ice regime (pyrochlore J± ≲ 0.05 Jzz, T ≪ Jzz): the energy relaxes over 10³–10⁴ sweeps at 128 sites,
  T = 0.005 Jzz (off-diagonal operators build up slowly: a loop switches bonds with ~2% probability per visit). Use
  long thermalization (≥ 10⁵ sweeps there) and quote seed-scatter errors over ≥ 8 seeds.
- G samples stay right-skewed in that regime even at the automatic ε: in-run bin errors are reliable to ~10%, but
  rare large loops move short runs; use the seed scatter.
- C = (⟨n²⟩ − ⟨n⟩² − ⟨n⟩)/N cancels two terms of order ⟨n⟩ ≈ βN(ε + |e|) to leave C·N, so its noise grows like
  β(ε + |e|), and the large automatic ε of the spin-ice regime makes it worse: at 16 sites, J± = 0.04 Jzz,
  T ≤ 0.02 Jzz the error of C was 0.13–0.59 for C ≤ 0.26. There, take C from dE/dT on a temperature grid (E is
  resolved to ~10⁻⁵) or from the worm.
- Periodic XXZ rings at Δ < 0 have a small S^z = ±1 gap (≈ 0.68/L at Δ = −0.5, against 4.4/L at Δ = 1), so β = 4L
  is not the ground state there; take β from `exact.bethe_xxz_e0(L, Δ, M=L/2−1)` (test
  `test_bethe_sectors_and_ground_state_temperature`).

## Replica exchange (`qmc-sse pt=1`)
The swap of two SSE configurations between β_a and β_b is accepted with min(1, (β_b/β_a)^(n_a − n_b)): only the
operator numbers enter. n is close to Poisson around ⟨n⟩ = β·(sum of the diagonal shifts − E), and with the automatic
ε of the spin-ice regime the shifts dominate (16 sites, J± = 0.04 Jzz: ⟨n⟩·T = 80.5 and sd(n) = √⟨n⟩ to 0.1%). The
expected acceptance of a pair is then ≈ erfc(δ√⟨n⟩/2), δ = ln(T_b/T_a), so the spacing must shrink like 1/√⟨n⟩, which
grows with N, β and ε. The worm's swap involves only kinks and the energy, so a much sparser ladder swaps there.
- Example: 12 temperatures from 0.0068 to 0.024 Jzz (δ = 0.116; ⟨n⟩ = 3300–11850) on the 16-site pyrochlore at
  J± = 0.04 Jzz give a predicted acceptance of 4·10⁻¹⁸ to 1.2·10⁻⁶ per pair; one swap was accepted in 1.76·10⁷ tries,
  while the worm swapped at 0.57–0.76 on the same ladder.
- `qmc_suite.sse.pt_swap_acceptance(T, n, n_var)` predicts the rate per pair from a run's thermo.csv (`n`, `n2`). It
  equals the measured rate from 0.48 down to 0.003 (test `test_pt_sse_swap_rate_is_the_operator_number_prediction`).
  Check `pt.csv` against it before trusting an SSE ladder.
- `qmc_suite.sse.pt_ladder(T_anchor, n_beta, target)` keeps the given temperatures and splits each interval in ln T
  until every pair is predicted to swap at ≥ target. Measure n_beta = ⟨n⟩·T in a short run. For the range above,
  target 0.25 needs 71 replicas (about 6× the worm's 12) and ~6× the work per sweep; on that ladder the measured swap
  rates were 0.26–0.35 (as predicted), with 551–620 round trips per run in 2·10⁵ sweeps, and E, C, Gs, Gc agreed with
  exact diagonalization. In the spin-ice regime the worm is the cheaper replica-exchange engine.

## Comparing with exact results
E, G_same and G_cross are measured on the same configurations; between seeds they correlate at |r| = 0.84–0.99 on
the 16-site pyrochlore at T ≤ 0.04 Jzz. A χ² of their z values as if independent is miscalibrated (a correct 48-value
set fails a p ≥ 0.01 rule ~5% of the time). Compare several observables of one point with Hotelling's T² and the
seeds' covariance (`qmc_suite.analysis.hotelling_vs_ref`; `hotelling_two_sample` for two QMC data sets; `combine_p`
over points; tests `tests/python/test_stats.py`).
