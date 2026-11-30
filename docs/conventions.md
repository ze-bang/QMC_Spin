# Conventions

These hold for every engine, every exact reference and every export to exact diagonalization.

## Spins, basis and terms
- Spins S = 1/2 (not Pauli matrices). Basis: products of S^z eigenstates; bit i of a basis state = 1 means site i up;
  S^z_i = s_i/2 with s_i = ±1. Energies are in the unit of the couplings, k_B = 1.
- Terms of `Model` (one amplitude per object): `zz` J S^z_i S^z_j; `hz` h S^z_i; `hop` −t (S⁺_i S⁻_j + h.c.);
  `hx` −λ (S⁺_i + S⁻_i) = −2λ S^x_i; `loop` −K (O_l + O_l†), where O_l flips an alternating loop; and an explicit
  `constant` (never hidden: e.g. the +3N Jzz/4 of a hard-core boson map). Not every engine takes every term
  (README, "What it computes").
- Gauge g_i = ±1: a fixed sign change of basis states. It changes only the sign certificate (`Model.sign_problems()`),
  never the physical matrix elements or the spectrum. Engines sample the gauged model and report physical
  correlations with the gauge signs restored.

## Models with helpers
- `xxz(cluster, shell, Jz, Jxy, h=0)`: H = Jz Σ S^z_i S^z_j + Jxy Σ (S^x_i S^x_j + S^y_i S^y_j) − h Σ S^z_i over the
  bonds of neighbour shell `shell`, i.e. hop amplitude t = −Jxy/2. Bipartite antiferromagnets become sign-free with
  the sublattice (Marshall) gauge, which `find_gauge` finds for any unfrustrated sign pattern.
- `pyrochlore_xxz(cluster, Jzz, Jpm, h=0, lam=0)`: H = Jzz Σ S^z_i S^z_j − J± Σ (S⁺_i S⁻_j + h.c.) − h Σ S^z_i
  − λ Σ (S⁺_i + S⁻_i), bonds = the 6 pairs of every tetrahedron (3N bonds). J± ≥ 0 is the sign-free (zero-flux) side.
  In the local frame of each site this is the XXZ model of quantum spin ice; λ is a transverse field.
- `pyrochlore_rtfim(cluster, Jzz, h, field, delta)`: H = Jzz Σ S^z_i S^z_j − h Σ (n·z_i) S^z_i − Σ Δ_i S^x_i with
  n = field/|field| and local axes z_i, i.e. hz amplitude −h (n·z_i) and hx amplitude λ_i = Δ_i/2; a negative Δ_i
  sets the gauge g_i = −1.

## Lattices and clusters
- Unit cells: chain, square, triangular, honeycomb, kagome, pyrochlore. Clusters are integer supercells M of the
  primitive cell, named `<lattice>:L=6` (L × L [× L], diagonal) or `<lattice>:M=a,b,c;d,e,f;g,h,i`.
- Pyrochlore: cubic lattice constant 1; fcc primitive vectors (0,½,½), (½,0,½), (½,½,0); basis 0, (0,¼,¼), (¼,0,¼),
  (¼,¼,0) for sublattices 0–3. `pyrochlore:L=L` is the L³ conventional cube (N = 16 L³ sites); `pyrochlore:N=32`,
  `N=64`, `N=128` are the cubic-symmetric clusters with that many sites. `Cluster.site_order("cubic")` and
  `site_order("primitive_scan")` give the permutations to two site orders common in other pyrochlore codes
  (p[k] = index here of site k of that order).
- Pyrochlore local axes (`pyrochlore_local_z`): z_b points from the site into its up tetrahedron, z = (1,1,1),
  (1,−1,−1), (−1,1,−1), (−1,−1,1) over √3 for sublattices 0–3, so a [111] field has n·z = 1, −1/3, −1/3, −1/3.
- Pyrochlore loops (`Cluster.loops(max_len)`): simple cycles of the tetrahedron graph, typed 0 hexagon, 1 eight-site
  (two hexagons sharing a bond), 2 ten-site (two hexagons sharing a site), 3 ten-site chain (three hexagons), −1 other.
  Cycles that wind around the periodic cluster are flagged.
- Polarization sector of an ice state: P = Σ_i s_i e_sub(i), e = (−1,−1,−1), (−1,1,1), (1,−1,1), (1,1,−1).

## Observables (per site unless stated)
- Transverse Green's functions: G_ij = ∫₀^β dτ ⟨S⁺_i(τ) S⁻_j + S⁻_i(τ) S⁺_j⟩ (no factor ½); group sums
  G<a>_<b> = (1/N) Σ_{i∈a, j∈b} G_ij; for the pyrochlore Gs = ¼ Σ_a G_aa (same sublattice), Gc = (1/12) Σ_{a≠b} G_ab,
  χ_E = 4 Gs + 12 Gc (response to a uniform −λ Σ (S⁺ + S⁻)), χ_111 = (4/3)(Gs − Gc) (field pattern 1, −1/3, −1/3, −1/3).
- Stiffness ρ_s = Σ_a ∂²F/∂A_a² / (d N) for a hop phase e^{iA·(r_j − r_i)} on S⁺_j S⁻_i.
- Transverse-field Ising pyrochlore: M = (4/N) Σ (n·z_i) S^z_i per tetrahedron (saturation 1); bond-class energies
  per tetrahedron (N/2 of them).
