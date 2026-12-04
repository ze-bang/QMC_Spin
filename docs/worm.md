# Continuous-time worm and replica exchange

Code: `core/include/qmc/worm.hpp`, `core/src/worm.cpp`, `core/include/qmc/pt.hpp`, `apps/qmc_worm.cpp`; Python
`qmc_suite.run_worm` (runs the program), `qmc_suite.Worm` and `qmc_suite.worm.simulate` (in process). Tests:
`tests/python/test_worm.py`, `tests/python/test_worm_field.py` (field direction, random transverse fields, line flips).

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
- **World-line flips** (`lineflip=<rate>`): after each Z-sector update (and hexagon move), with that probability, the
  whole world line of a random site is flipped (its field nodes swap raising and lowering), accepted with
  min(1, e^{−ΔS}); sites carrying a kink are skipped. A direct move for a site with λ_i = 0 and no hop partner (e.g.
  J± = 0 with random transverse fields that vanish on some sites), which the worm reaches only through a worm that
  wraps the whole time circle on that site.
- **Field-node moves** (`fieldmove=<rate>`): after each Z-sector update, that many local moves of the transverse-field
  nodes on average, each one of three: insert two field nodes on a random site with λ_i > 0 (a heat-bath segment, as a
  worm creation with both ends parked at once), remove two adjacent field nodes of one site (the inverse), or move one
  field node by heat bath between its neighbouring events. Without them the number of field nodes changes only through
  worm creation + parking and unparking + closing, whose rate falls with the worm weight η: with many field nodes (large
  λ_i β on part of the sites) the plain worm relaxes them over 10⁴ and more sweeps (at 432 sites with Δ_i = 0 on three quarters
  of the sites and Δ_i ~ 4 Jzz on the rest, T = 0.044 Jzz, E and the event count still drifted after 4·10⁴ sweeps). Exact in detail: each labelled insertion
  and removal are inverse moves with acceptance min(1, λ_s² n_fs β Ω / n_F) and its inverse (n_fs sites with λ > 0, n_F
  field nodes after insertion, Ω the heat bath's normalization).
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

## Field direction and random transverse fields (pyrochlore)
`field=x,y,z` makes the model the random-transverse-field Ising pyrochlore of `qmc-tfim` (docs/sse_ising.md) plus the
hop term, in the local frames (k_B = 1, any energy unit):

  H = Jzz Σ_⟨ij⟩ S^z_i S^z_j − J± Σ_⟨ij⟩ (S⁺_i S⁻_j + h.c.) − h Σ_i (n·z_i) S^z_i − Σ_i Δ_i S^x_i,   n = field/|field|,

with z_i the local axis of site i (n·z = 1, −1/3, −1/3, −1/3 on the four sublattices for n = [111]). The transverse
term is −Σ Δ_i S^x_i = −Σ (Δ_i/2)(S⁺_i + S⁻_i), so λ_i = Δ_i/2; J± ≥ 0 and Δ_i ≥ 0 are sign-free. Δ_i = 2 `lam` on
every site, or per site: `dist=delta|halflorentz|gauss|box` with `value`, `W`, `cutoff`, `mean`, `sigma`, `lo`, `hi`,
`disorder_seed`, `realization` (the same draw as `qmc-tfim`, `qmc_suite.draw_disorder`), or `delta_file=<one Δ_i per
line>`. Per-site Δ_i also work without `field=` (then −h Σ S^z_i) and with `model=xxz`. `disorder.json` records the
Δ_i (as `qmc-tfim`), the manifest the realization and the field direction. `lineflip` defaults to 1 whenever
`field=` or per-site Δ_i are given, `fieldmove` to 1 when these keys are given and some Δ_i (or `lam`) is non-zero (0
otherwise, so runs without these keys are unchanged). `worm.csv` then has the line-flip counts and the field-node
move counts (`field_insert_acc`, `field_insert_att`, `field_remove_acc`, `field_remove_att`, `field_shift_att`).

With `field=`, `thermo.csv` has these columns after the others (jackknife errors over every bin):
- `Mn` = (4/N) Σ_i (n·z_i) ⟨S^z_i⟩, per tetrahedron, saturation 1 (the `M` of `qmc-tfim`; the worm's own `M` column
  stays the uniform ⟨S^z⟩ per site at τ = 0);
- `dMndT` = d⟨Mn⟩/dT = β² N (⟨M̄ e⟩ − ⟨M̄⟩⟨e⟩), e the energy per site of the configuration;
- `chin` = d⟨Mn⟩/dh = β (N/4) (⟨M̄²⟩ − ⟨M̄⟩²), the uniform susceptibility along n per tetrahedron (Kubo: exact although
  Σ (n·z_i) S^z_i does not commute with H);
- `Sz<g>` = ⟨S^z⟩ per site of sublattice g, in the local frame.
They come from the time averages M̄ = (4/N) Σ_i (n·z_i) (1/β) ∫₀^β S^z_i(τ) dτ of configurations in the Z sector, taken
at 4 equally spaced updates of every sweep (fixed positions, so the Z-sector average is unbiased). The raw per-sweep
sums are `Zm`, `MnZ`, `Mn2Z`, `EmZ`, `MnEZ`, `Sz<g>Z` in `bins.jsonl` (`WormTables::obs_names`); in Python set
`WormSpec.mw`, `mnorm`, `nmeas` and `qmc_suite.worm.simulate` returns the same quantities. Exact references:
`qmc_suite.exact.projected` (dense ED with the Kubo susceptibility) and `exact.trace_projected` (complete-basis
Lanczos trace, up to ~18 sites without symmetry).

Example (432 sites, a file of 432 Δ_i):

    qmc-worm model=pyrochlore cluster=pyrochlore:L=3 Jzz=1 Jpm=0.1 field=1,1,1 h=3 delta_file=deltas.txt \
             T=0.03,0.05,0.1,0.2,0.5 anneal=1 sweeps=60000 therm=20000 seed=1 out=runs/x

Checks: at 16 sites with random Δ_i (a quarter of the sites broad, the rest zero), J±/Jzz ≈ 0.1 and 0.2, T/Jzz from
0.03 to 2 and fields from zero to near saturation, E, C, `Mn`, `dMndT`, `Sz<g>` and `chin` agree with the
complete-basis trace within the scatter of 16 seeds; at J± = 0 on 432 sites they agree with `qmc-tfim`; with
hexagon moves they agree with runs without them; without the new keys the output is byte-identical to earlier
versions. At 432 sites and J±/Jzz ≈ 0.1, 2000 + 5000 sweeps were not enough to thermalize every temperature: use
long runs (20000 + 60000 sweeps were enough at J± = 0), several seeds, and check the `not-thermalized` flag.

Hexagon moves need a uniform J± and work with any Δ_i (field nodes on a hexagon site move with it as a pair). They
are accepted only where kinks and field nodes are sparse on the hexagons, the regime they were built for (J± ≲ 0.06 Jzz
at T ≲ 0.015 Jzz). At J± ≳ 0.1 Jzz or T ≳ 0.05 Jzz nearly every insertion is blocked (0 of ~2·10⁴ attempts at L = 2,
J± = 0.15–0.22 Jzz, T = 0.05–0.1 Jzz, with or without random Δ_i); there `hex=` only costs time, and the worm makes ring
exchanges through its own kinks.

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
