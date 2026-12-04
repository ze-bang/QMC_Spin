# General models: `qmc-gsse` and spin_model files

`qmc-gsse` (C++ `SseGeneral`, `qmc/sse_general.hpp`) is a directed-loop stochastic series expansion (SSE) for any spin
model whose terms act on one or two sites, with any spin S = 1/2, 1, 3/2, ... on each site (sites may differ), provided
the model is free of the sign problem after a rotation by pi about the local z axis of some set of sites (a *gauge*).
It reads the shared model file `spin_model/1` (the `spin_model` package; its `docs/spec.md` is the format). Every
other model is refused with the reason; nothing is ever dropped silently.

The older engines stay as they were: `qmc-sse` (spin-1/2 U(1) XXZ models, with winding and Green's-function
estimators), `qmc-tfim` (transverse-field Ising), `qmc-worm` (continuous time). `qmc-gsse` is the general one.

## Use

```bash
python -m qmc_suite.spinmodel explicit model.json > model.explicit.json   # lattice form -> explicit form (+ hash)
python -m qmc_suite.spinmodel certificate model.json                       # is it sign-free, under which gauge
qmc-gsse model=model.explicit.json T=0.5,1,2 sweeps=100000 therm=10000 seed=1 out=runs/x
qmc-gsse model=model.explicit.json dry=1                                   # certificate and vertex tables only
```

```python
from qmc_suite import spinmodel as smf
m = smf.load("model.json")                         # spin_model.Model (lattice or explicit form, any S)
smf.support(m)                                     # which engine claims it, and why the others refuse it
res = smf.run_gsse(m, "runs/x", T=[0.5, 1.0], sweeps=100000)
res["E"], res["C"], res["chiz"]                    # (mean, error) arrays over T
smf.thermal_reference(m, [0.5, 1.0])               # exact values for small models (dense ED)
```

`qmc_suite.spinmodel` also converts between spin_model documents and the suite's own `Model` (`to_document`,
`to_qmc_model`, spin 1/2 only: zz, hz, hop, hx, loop terms), and writes the six built-in lattices as spin_model
lattice-form documents with the same site order (`lattice_document("kagome:L=3")`; checked against `Cluster.named` in
`tests/python/test_spinmodel.py`). The package `spin_model` is imported if installed (`pip install .` installs it at a
pinned commit); otherwise a source tree finds it through `$SPIN_MODEL_SRC` (a spin_model clone) or a copy in
`vendor/spin_model`, if the tree has one.

## What is supported, and what is refused

| Input | Treatment |
|---|---|
| explicit form, product terms (`c`, `ops`, `hc`) | read |
| lattice form, shortcuts (`exchange`, `field`, `single_ion`, `chirality`) | refused by the C++ reader: expand with `python -m qmc_suite.spinmodel explicit` |
| `"bc": "infinite"` | refused (an infinite chain of cells is for DMRG) |
| a term on three or more sites (ring exchange, scalar chirality) | refused, with the terms |
| a bond whose terms are not Hermitian on their own | refused |
| complex off-diagonal elements | refused (sign problem) |
| off-diagonal elements of both signs in one parity class of one bond (e.g. S^x_i S^z_j) | refused (sign problem) |
| a positive element with even level changes on every site (no rotation changes its sign) | refused (sign problem) |
| a frustrated set of signs (e.g. antiferromagnetic triangles) | refused, naming the cycle of sites and the elements |
| everything else: any one- or two-site term, any S, mixed S | run |

The sign certificate here is per bond, as the SSE needs it: each bond matrix (with the one-site terms of its sites
shared out, below) must have real off-diagonal elements <= 0 after one common gauge. spin_model's own certificate
(`spin_model.sign_certificate`, reported beside it by `qmc_suite.spinmodel.certificate`) looks at the whole H; the two
agree on every example of the spin_model library except where the engine has no vertex for a term (ring exchange: sign-
free, but on four sites).

## Method

**Decomposition.** The terms on a pair of sites {i, j} sum to the bond matrix H_ij; the terms on one site i sum to H_i,
which is shared equally by the z_i bonds that contain i (H_ij += H_i / z_i), or becomes a one-site vertex when no bond
contains i. A sum that is a multiple of the identity joins the constant. Sites with no terms at all are free: the
update gives them a uniformly random level.

**Gauge.** A rotation by pi about local z on the sites with g_s = 1 multiplies the element of a transition that changes
the level q_s (m_s = q_s - S_s) by dq_s by (-1)^(sum g_s dq_s). Every non-zero off-diagonal element gives one parity
equation over GF(2); a union-find with parities (sites plus a ground node for single-site parities) solves them or
finds the conflicting cycle.

**Vertices and weights.** H = shift - sum_b W_b with W_b = C_b - H_b in the gauged basis: diagonal weights
C_b - H_diag >= eps_b, off-diagonal -H >= 0; shift = sum_b C_b + constant. The diagonal update is the usual one
(alias proposal over the bonds, Metropolis insertion and removal, adaptive cutoff).

**Directed loops for any S.** The loop head carries a change of +-1 of the level on its leg. Entering leg e of a vertex
in state s with change d gives the intermediate state u = s + d @ e; the exit (x, d') gives s' = u + d' @ x. All
entrances with the same u form one linked set, whose elements t = u + d @ y are the states reachable from u. The exit
probabilities come from a symmetric matrix A with row sums w_i = W(t_i): lay the weights end to end on a circle of
length S = sum w_i, shift every interval by S/2, and let A_ij be the overlap of shifted interval i with interval j.
Then A_ij = A_ji (detailed balance), sum_j A_ij = w_i, and the bounce A_ii = max(0, 2 w_i - S) is the least any
solution allows. For two or three elements this is the usual unique solution. A loop starts at a uniformly chosen leg
with change +1 or -1 (probability 1/2 each; no loop if the level would leave [0, 2S]); the start leaves a defect on its
link, and the loop closes when the head makes the two ends of that link equal again (for S >= 1 the head may pass the
defect first).

**Open loops (terms with odd level changes).** A closed loop changes two legs per visit (or one leg by 2). For S = 1/2
the parity of a vertex's summed leg levels therefore never changes, and a vertex of a term like S^x (one level change)
can never appear. When some vertex type has states with an odd change, half of the loops are open: the head is born at a
uniformly chosen vertex (s -> s + d @ x) and dies at a vertex whose linked set allows it (s -> u). The linked set of u
then also holds u itself, with weight W(u); the same half-shift solution gives the birth, pass and death probabilities
with detailed balance, and the uniform choice of the birth vertex matches the reverse loop's. Models without odd
changes (all U(1) models, and e.g. a pure (S^x)^2 single-ion term) use closed loops only.

**eps.** `eps=auto` (default) picks, per vertex type, scale = (spread of the diagonal of H_b) + (largest |off-diagonal|)
and the smallest eps in scale x {0.1, 0.15, ..., 4} that minimises the summed bounce weight of the linked sets, then
raises it along that list until no entrance bounces with probability > 0.25. A floor > 0 keeps every diagonal vertex
allowed (eps = 0 is not ergodic on lattices with odd cycles).

## Estimators (`thermo.csv`, per site)

| Column | Definition |
|---|---|
| `E` | (shift - n / beta) / N |
| `C` | (<n^2> - <n>^2 - <n>) / N, jackknife over every bin |
| `M`, `M2` | M = sum_i m_i at tau = 0, divided by N; M2 = (1/n) sum_p M_p^2 / N, equal time (M_p after operator p) |
| `chiz` | <Xz> - beta N <M>^2 with Xz = beta / (n (n + 1)) [(sum_p M_p)^2 + sum_p M_p^2] / N (Kubo), jackknife |
| `Ms`, `Ms2`, `chis` | the same for M_s = sum_i w_i m_i; w_i = (-1)^g_i by default when the gauge is not trivial (`pattern=gauge`), or given (`pattern=file:<path>`) |
| `P<m>`, `E<m>` | with `sectors=m1,m2,...` (U(1) models): the weight of the total-S^z sector m and its energy per site (shift - <n w_m> / (<w_m> beta)) / N |

m_i = q_i - S_i is S^z in each site's own frame. Sector energies give gaps between sectors: with a field h along z
that brings two sectors close, E(m+1) - E(m) + h (times N) is the gap at low T. Errors come from the bins (`bins.jsonl`
keeps every bin of every observable). The run folder is the suite's usual one: `manifest.json` (build, seeds, options,
the spin_model hash from the file's meta, the engine's own model hash, the gauge), `bins.jsonl`, `summary.csv`,
`thermo.csv`, `loops.csv` (loops per sweep, mean length, bounce fraction, loops that did not start, aborts), `vertex.txt`
(solved tables), `checkpoint/`.

## Validation

Tier 0 (`tests/python/test_gsse.py`, `tests/python/test_spinmodel.py`): detailed balance and least bounce of every exit
table (closed and open loops); every estimator against exact thermal averages on small models of every kind (spin 1/2,
1, 3/2, mixed, U(1) or not, one-site vertices, free sites, field-split sectors); the reader, the certificate and the
refusals; run folders deterministic for any thread count and resumable. Tiers 1 and 2: the spin-1 Heisenberg chain
(ground-state energy per site and Haldane gap), the spin-1/2 and spin-1 square-lattice Heisenberg antiferromagnets, and
every sign-free example of the spin_model library against exact diagonalization; the results are in docs/validation.md
("Larger checks made during development").

## Limits

- Terms on three or more sites are refused. One-site terms are shared equally among a site's bonds; a model that a
  different split would make sign-free may be refused (the reason names the elements).
- No replica exchange, no winding or off-diagonal (Green's function) estimators: for spin-1/2 XXZ models `qmc-sse` has
  them and is faster.
- Vertex tables grow as (2S+1)^8 per two-site type; types beyond ~5e7 table entries are refused.
- In regimes where the loops are long (large S, low T, large clusters), the number of loops per sweep is adapted during
  thermalization so that a sweep visits about 2n vertices.
