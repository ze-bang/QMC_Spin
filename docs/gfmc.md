# Green's-function Monte Carlo with fixed node

Code: `python/qmc_suite/gfmc/` (Python/JAX, float64), on the suite's lattice and model layers.

## What it is
A ground-state projector: M walkers in the S^z basis evolve in continuous imaginary time under exp(-tau (H - E_T)),
with no time-step error, and are resampled every `dtau` (systematic reconfiguration at fixed M). The weights a
reconfiguration discards are put back by the Calandra-Buonaura-Sorella correction over a window of L intervals, so
E(L) converges to the projected energy as L grows.
- **Exact** on a model that is sign-free in its gauged basis (every off-diagonal element -amp <= 0 after `Model.gauge`)
  with a positive guide: the result is E0, with only statistical error.
- **Fixed node** with a signed guide (ten Haaf et al. 1995): moves that would change the guide's sign are removed and
  their weight goes to the diagonal, so the walk samples H_FN, and E_FN >= E0 for any guide. With `gamma` > 0 the walk
  samples H^gamma = H + (1 + gamma)(H_FN - H); E(gamma) is concave in gamma with E(-1) = E0, which gives the two-point
  bound below. The node guide (signs and the fixed-node diagonal term) and the importance guide (the sampling) can be
  different (`Product(node=, importance=)`).
- **Forward walking**: pure ground-state averages of any diagonal operator, from the walkers' descendants after K more
  intervals: C_ij (`cij`, written to `fw_cij.npz`), the monopole density (`mono`), the flippable-hexagon fraction
  (`flip`), S(q) at listed wave vectors (`sq:qx,qy,qz;...`, q in units of 2 pi), and Hellmann-Feynman gradients dE/dc
  of the couplings of the bulk model. K = 0 is the mixed estimator
  <psi_T|O|Phi>/<psi_T|Phi>; every output labels it `mixed`, never `pure` or `gradient`.

### Moves
One move table covers every model (`models.py`): `hop` (i, j) flips an antiparallel pair (exchange, the full XXZ),
`loop` flips an alternating loop (loop flip: the ring and bulk models on the ice manifold, which keep the walkers in
one winding sector), `hx` flips one site (transverse field). The bulk model's environment-dependent amplitudes
(hexagon K = Khex - c7 (nu - nu_mean), eight-site a8 + b8 N_par, ten-site chain, site-sharing, RK V) are given as
numbers in Jzz units; at leading order in x = J±/Jzz, Khex = 12 x^3 (Hermele, Fisher and Balents 2004).

### Guides (`qmc_suite.gfmc`)
A guide is any object with `label`, `signed`, `log_psi(X)` (X: (M, N) int8 spins +-1 -> complex log|psi| + i phase)
and, optionally, `log_ratios(X, sites, flips)` for the listed moves. Guides are written in the model's gauged basis.
| Guide | psi(x) |
|---|---|
| `Uniform()` | 1 |
| `HexJastrow(alpha)` | exp(alpha F), F = number of flippable hexagons |
| `MonopolePenalty(a, b=0, sign=...)` | exp(-(a/4) sum_t Q_t^2 - (b/4) sum_<t t'>_2 Q_t Q_t'), Q_t = sum of the four spins of tetrahedron t; sign `trivial`, `U`, `dress`, `Udress`; `default_monopole_a(J±)` = min(0.5, 0.2 ln 1/abs(J±)) |
| `LoopJastrow(beta)` | exp(sum_type beta_type F_type), beta = (hexagon, eight, chain, site) |
| `SignRule(kind)` | sign only: `U` = (-1)^{f.n}, `dress` = (-1)^{sum_t abs(Q_t)/4}, `Udress` both |
| `g1 * g2` | product (`Combined`) |
| `Product(node=G, importance=I)` | signs and fixed-node term from G, sampling from abs(I) |
| `CallableGuide(fn, signed=True, label=...)` | any function X -> complex log psi, e.g. a Flax `model.apply` with its variables |
| `TabulatedGuide(states, amps)` | an exact vector on a small Hilbert space (states: uint64 bit strings, bit i = up) |

Built-in guides are local: the engine updates them from small tables, so a move costs O(1). A `CallableGuide` without
`log_ratios` is evaluated on the move-applied configurations in chunks (`callable_chunk`) that fit `mem_budget`. The
suite never imports NetKet or any project's code: a network stays in its project, which passes the callable.
`MonopolePenalty` with b != 0 is refused unless `allow_pair_binding=1`, and such runs carry the flag `pair-binding`
(b != 0 binds monopole pairs into crystals).

## Command line
```
qmc gfmc run   model=... cluster=... guide=... out=<new folder> [options]
qmc gfmc plan  model=... cluster=... guide=... [walkers= mem_budget=]      # memory plan, nothing run
qmc gfmc bracket model=pyrochlore_xxz cluster=... Jpm=<abs J> guide_minus=<g> [guide_plus=monopole gamma=1] out=<folder>
```
Models: `model=pyrochlore_xxz Jpm= [Jzz=1 h=0]`, `model=ring [K=1 classes=hex(+eight+...)] [sector=Px,Py,Pz]`,
`model=bulk Khex= c7= nu_mean= a8= b8= Kchain= Ksite= V=` (Jzz units), `model=chain L_chain=
[Jz=1 Jxy=1 marshall=1]`. Clusters are any `Cluster.named` string (general FCC supercells, 16 to 3456 sites).
The keys outside `[...]` have no default: a command without `model=`, `cluster=` (`L_chain=`, the number of sites,
for the chain), `Jpm=` or one of the bulk couplings is refused with a message that names the key.
Guides: `guide=<g>[*<g>...]` (default `guide=uniform`) with `<g>` = `uniform`, `hexjastrow:0.15`,
`loopjastrow:bh,b8,bc,bs`, `monopole[:a=..,b=..,sign=..]` (without `a=`, a = min(0.5, 0.2 ln 1/|J±|) from `Jpm=`),
`sign:U|dress|Udress`; `node=<g> importance=<g>` for separate guides (default `importance=uniform`);
`sign_order=primitive_scan` takes the U sign rule's free variables in the order `Cluster.site_order("primitive_scan")`
(without it they follow the suite's site order; any other value is refused).
Options (defaults in `run.DEFAULTS`): `walkers` (2048), `dtau` (0.1), `n_eq` (100), `n_meas` (1000) intervals,
`L=0,5,10,20,40,80` (windows), `seed`, `gamma` (0), `fw=0,20,40` (forward-walking lags K) with `fw_obs=cij,mono,flip`
or `fw_obs=sq:qx,qy,qz;...`, `fw_every`, `fw_L`, `grad=0,25,50` (gradient lags, bulk model), `device=auto|cpu|gpu`,
`mem_budget=2G`, `checkpoint_every`, `stop_after`, `init=ice|random`, `init_sweeps`, `allow_dirty`.
Python: `gfmc.run(problem, guide, out, **options)` returns the result dict; `X0=` starts from given walkers (recorded
in the configuration hash as `init = given:<sha256>`).

## Run folder
`manifest.json` (build: python source commit and compiled core; config, problem, guide label and parameter hash,
device and JAX versions, memory plan), `bins.jsonl` (one row per measured interval), `summary.csv` (E(L) per window
with block-jackknife errors, forward-walking rows), `result.json` (all of it plus flags and diagnostics), `fw_cij.npz`
(forward-walking C_ij), `checkpoint.npz` while running. A folder with a summary is refused (never overwritten); a
folder with a checkpoint resumes, bit-identically to an uninterrupted run on the same device and build.
Walkers start from independent draws of the suite's ice sampler (pyrochlore; loop-flip models in sector (0,0,0)
unless `sector=` says otherwise) or random S^z = 0 states, never from tiled cell states (which froze
the population).

Flags in `result.json`: `fixed-node` (some move violated the guide's signs: E is an upper bound E_FN, not E0), `gamma`
(E(gamma) >= E_FN), `heavy-tail` (mean of max(w)/mean(w) over intervals above 8: the perturbative monopole guide
a = ln(1/J±)/2 is the known case, at 16 sites and J± = 0.1; its heavy-tailed weights bias the energy upward at any
walker number), `not-equilibrated` (the two halves of the run differ
by more than 3 sigma), `few-independent` (fewer than 50 independent intervals), `population-bias` (see Limits),
`pair-binding`. `device=gpu` raises when JAX sees no GPU, and the platform used is in the manifest (a silent
CPU fallback runs jobs 50x slower unnoticed).

## Error analysis
E(L) = sum_i Gamma_i e_i / sum_i Gamma_i, Gamma_i = prod_{j=0..L} wbar_{i-j}, with a 20-block jackknife over
consecutive intervals and tau_int (Sokal) of the mixed-energy series as an audit. Seeds are combined with
`qmc_suite.analysis.combine_seeds` (the quoted error is the seed scatter). Report E at a window L where E(L) has
stopped moving within its error.

## Limits
- **Finite population.** When the sd over intervals of log Gamma at the longest window (`sd_log_gamma` in result.json)
  exceeds 1, the correction is carried by a few intervals and E(L) can stay above E0 by many errors; such runs are
  flagged `population-bias`. Fix: more walkers, a better importance guide or a shorter dtau. Seen on the
  Heisenberg chain with a uniform guide (1024 walkers, dtau 0.5: +2.5 to +4.9 sigma at 32-128 sites); with walkers
  128 L and dtau 8/L every chain agreed with the Bethe ansatz. The reconfiguration stops
  converging beyond ~3456 sites on the ring model; the suite flags it and does not fix it.
- **Throughput.** On one H100 MIG slice (3g.40gb), the ring model at 8192 walkers takes 0.51 s per interval at 1024
  sites and 4.2 s at 3456 sites. Fixed node with a network `CallableGuide` (a 64-site network) takes 4-8 s per
  interval on a slice. Correctness is not affected.
- **GPU runs** are reproducible in distribution, not bit for bit; bit-identity is claimed on the CPU only.

## Validation
Tier 0: `tests/python/test_gfmc.py`: one interval of the walk against exp(-tau H^gamma_FN) built explicitly (6-site
chain with a signed tabulated guide and a separate importance amplitude; 16-site pyrochlore), local energies against
the rows of H_FN, zero variance with the exact ground state as guide, bulk-model tables and gradients, bit-identical
rerun and resume, refusal of a foreign checkpoint, and five known GFMC failure modes (tiled starts, the heavy-tailed
perturbative guide, K = 0 labelled as a gradient, pair binding at b != 0, silent JAX CPU fallback), plus the
population-bias flag, given start walkers and the ice rule of every forward-walking C_ij block.
Larger checks made during development, several independent seeds per point (pass rule of docs/validation.md: seed
scatter through Student's t, Hotelling's T^2 per point, pass at p >= 0.01 and no |z| > 4; the code that ran them is not
part of this repository), every check passed:
Heisenberg chains after the Marshall rotation against the Bethe ansatz at 16-128 sites; fixed node against the lowest
eigenvalue of the explicitly built H^gamma_FN on frustrated 16-site clusters; the 32-site pyrochlore XXZ (J± = +0.05)
against exact diagonalization (recomputed with QED_Spin through `qmc_suite.qed`); and the 64-site ring model against exact
diagonalization.
