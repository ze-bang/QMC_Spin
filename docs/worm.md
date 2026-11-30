# Continuous-time worm and replica exchange

Code: `core/include/qmc/worm.hpp`, `core/src/worm.cpp`, `core/include/qmc/pt.hpp`, `apps/qmc_worm.cpp`; Python
`qmc_suite.run_worm` (runs the program), `qmc_suite.Worm` and `qmc_suite.worm.simulate` (in process). Tests:
`tests/python/test_worm.py`.

## What it is
A continuous-time worm algorithm (Prokof'ev–Svistunov–Tupitsyn type) in the S^z basis, with transverse-field nodes
(single-site flips) and, on the pyrochlore, hexagon ring-flip moves:
- **Models.** Any `Model` with zz, hz, hop and hx terms on any lattice, sign-free after the model's gauge (hop
  t g_i g_j >= 0, hx λ g_i >= 0); objects on the same pair are merged. Per-bond J and t, per-site
  μ_i = Σ_b J_b/2 − h_i and λ_i. Loop terms are refused.
- **Moves.** G sector: shift (heat-bath move of the head in time), jump and unjump (insert or remove a kink at the
  head), close, park (with field nodes: the two worm ends become two field nodes), swap of head and tail; Z sector:
  create or unpark (a random raising and a random lowering field node become the ends). Every time proposal is an
  exact heat-bath draw from the piecewise-exponential weight, so no time step or cutoff enters. The worm weight η is
  tuned toward P(G)/P(Z) = 1 during the first half of the thermalization. Detailed balance and the acceptance ratios
  are written out at the top of `worm.hpp`.
- **Hexagon moves** (pyrochlore, `hex=<rate>`): after each Z-sector update, with that probability, a ring flip of a
  random hexagon is inserted, removed or shifted as a whole cluster of three hops. Hexagons come from the lattice
  layer (`Cluster::loops(6)`), kept if their six tetrahedra and 6 + 12 sites are distinct: 128 at L = 2, 432 at L = 3,
  none at L = 1. They need a uniform hop amplitude.
- **RNG.** xoshiro256++ streams and unbiased bounded integers; one stream per temperature or replica, so runs are
  bit-identical for any thread count.

## Conventions (as `SseXxz`)
- E per site includes the constant (0.75 Jzz for the pyrochlore XXZ). C per site = β² N (⟨e²⟩ − ⟨e⟩²) − ⟨n_events⟩/N,
  with e the per-site energy estimator of a configuration and n_events the number of kinks and field nodes. X = ⟨Σ_i (S⁺_i + S⁻_i)⟩/N (= ⟨n_field⟩/(N β λ) for uniform λ).
- G_ij = ∫₀^β ⟨S⁺_i(τ) S⁻_j + S⁻_i(τ) S⁺_j⟩ dτ; G<a>_<b> = (1/N) Σ_{i∈a, j∈b} G_ij; pyrochlore Gs = mean of the 4
  diagonal sublattice pairs, Gc = mean of the 12 others, χ_E = 4 Gs + 12 Gc, χ_111 = (4/3)(Gs − Gc). Worm estimator:
  P(b⁺ at i, b at j)/P(Z) = 2 η β ∫ ⟨S⁺_i(τ) S⁻_j⟩ dτ. The factor 2 is easy to miss: head and tail are labelled ends,
  so each physical configuration is sampled twice (test `test_trap_g_factor_two`).

## Program `qmc-worm`
`qmc-worm model=pyrochlore|xxz cluster=... T=... steps=<updates per sweep> therm=<sweeps> sweeps=<sweeps>
bin=<sweeps> seed=... out=...` with `lam` (transverse field), `hex` (hexagon-move rate, pyrochlore),
`init=auto|ice|random|ordered`, `bc=open` (chains), `check=<sweeps>` (structural self-test), `eta`, `threads`,
`ckpt_every`, `stop_after`, `resume`; `qmc-worm --help` lists every key with its default. Three drivers:
independent temperatures (default); `anneal=1`, one chain from the hottest to the coldest temperature (η reset and
tuned again at each); `pt=1`, replica exchange. Output: `thermo.csv` (E, C, X, events per site, P(G), M, q0, the
G pairs, Gs, Gc, chiE, chi111 with jackknife errors over every bin; flags `not-thermalized`, `ordered-start`,
`dirty`), `worm.csv` (η, acceptance rates, hexagon moves, steps/s), `pt.csv`, `bins.jsonl` (raw per-sweep sums,
`WormTables::obs_names`), `summary.csv`, `manifest.json` (with the start state's overlap with the ordered ice state and
its number of flippable hexagons). The default start is a random ice state (pyrochlore) or random spins; the
ordered ice state (`init=ordered`) has no flippable hexagon, can freeze at low T, and is flagged in every row.

## Replica exchange (`qmc/pt.hpp`)
One driver for `qmc-worm pt=1` and `qmc-sse pt=1`. After every sweep, neighbouring temperatures (even pairs on even
rounds, odd on odd) swap configurations with log ratio (n_a − n_b) log(β_b/β_a) + (β_a − β_b)(Ū_a − Ū_b) for the worm
(Z sector only; n counts kinks and field nodes) and (n_a − n_b) log(β_b/β_a) for the SSE (any configuration).
`pt_feedback=<n>` runs n feedback iterations of the ladder (Katzgraber, Trebst, Huse and Troyer, J. Stat. Mech.
P03018 (2006): density ∝ sqrt(df/dT / dT) from the flow fraction f, damped in log T, end points fixed) in the first
half of the thermalization. `pt.csv`: swap rate per pair, the share of rounds where both were swappable, n_up, n_down
and f(T) per slot, round trips and their mean time. SSE ladders need about √⟨n⟩ more temperatures than worm ladders
(docs/sse_xxz.md, "Replica exchange").

## Limits found so far
- **Replica exchange has been checked on clusters up to 128 sites.** On the 432-site pyrochlore at J± = 0.045 Jzz,
  71 replicas made no round trip in 10⁵ sweeps: a swap needs both replicas in the Z sector (~0.24 of tries), and one
  crossing of the ladder by diffusion takes ~10⁵ sweeps. There, use the anneal driver (`anneal=1`) with the scatter
  over ≥ 8 seeds, or plan runs ~10× longer and check `pt.csv`'s round trips before trusting the ladder.
- The run flags `not-thermalized` (first and second half of E's bins differ by > 3 in-run σ) and `no-plateau:E` also
  appear in runs that agree with exact results; read them together with the seed scatter.
- Errors in thermo.csv come from a delete-a-block jackknife over every bin (≤ 32 blocks, `qmc/jackknife.hpp`).
