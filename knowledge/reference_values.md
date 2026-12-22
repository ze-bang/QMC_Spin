# Published reference values used by stage S7 (general models) tier 1

Each value was copied from its source on 2026-12-04 (abstracts read through the OpenAlex and arXiv APIs, which carry the
publisher's abstract text; the 1991 tables from the scanned journal PDF). Energies are in units of the exchange J of
H = J sum_<ij> S_i . S_j (spin operators, not Pauli matrices), per site.

## Spin-1 Heisenberg chain (S = 1, infinite chain)
- Ground-state energy per site e0 = -1.401484038971(4).
  S. R. White and D. A. Huse, Phys. Rev. B 48, 3844 (1993), DOI 10.1103/PhysRevB.48.3844. Abstract: "The ground-state
  energy per site of the infinite chain is found to be e0 = -1.401 484 038 971(4)."
- Haldane gap Delta = 0.41050(2), same abstract: "The excitation energy of the first excited state, a state with one
  magnon with momentum q=pi, is the Haldane gap, which we find to be Delta = 0.410 50(2)."
- Haldane gap Delta = 0.41048(6) (loop QMC): S. Todo and K. Kato, Phys. Rev. Lett. 87, 047203 (2001),
  DOI 10.1103/PhysRevLett.87.047203 (arXiv cond-mat/9911047). Abstract: "The magnitude of the first excitation gap is
  estimated to be 0.41048(6), 0.08917(4), and 0.01002(3) for S=1, 2, and 3, respectively."
  The two gaps agree (difference 2e-5, within the QMC error). Tier 1 judges against White and Huse, 0.41050(2).

## Spin-1/2 square-lattice Heisenberg antiferromagnet
- E/N = -0.669437(5). A. W. Sandvik, Phys. Rev. B 56, 11678 (1997), DOI 10.1103/PhysRevB.56.11678 (arXiv
  cond-mat/9707123). Abstract: "The extrapolated ground- state energy per spin is E=-0.669437(5)." (The value the
  stage-2 validation used.)
- Newer: e0 = -0.669441857(7). A. W. Sandvik, J. Stat. Mech. (2026) 043101, DOI 10.1088/1742-5468/ae4f80
  (arXiv:2601.20189): "The extrapolated ground state energy density is e0=-0.669441857(7) ...". It lies 0.97 sigma (of
  the 1997 error) below the 1997 value; tier 1 is judged against both (validation/gsse/params.py).

## Spin-1 square-lattice Heisenberg antiferromagnet
- No published quantum Monte Carlo ground-state energy with an error bar was found (searched 2026-12-04: Harada,
  Troyer and Kawashima 1998; Kim and Troyer 1998 (S = 1/2 only); Oitmaa and Hamer 2008 (figures only)).
- Series expansion: E0/N = -2.3279(3). Zheng Weihong, J. Oitmaa and C. J. Hamer, "Square-lattice Heisenberg
  antiferromagnet at T=0", Phys. Rev. B 43, 8321 (1991), DOI 10.1103/PhysRevB.43.8321; Table IV, spin-1 rows, column
  "Series estimate": -2.3279(3). Their Table V prints -2.3279(2); tier 1 uses the larger error, 3e-4. Hamiltonian
  (their Eq. 2.1) H = sum [S^z S^z + x (S^x S^x + S^y S^y)] at x = 1: the same convention.
- Other estimates, for context only (not used to judge): coupled cluster -2.3292 (LSUBm) and -2.3291 (SUBm-m), no
  error bar (D. J. J. Farnell, K. A. Gernoth, R. F. Bishop, arXiv:cond-mat/0103321); spin-wave expansion per bond
  E0 = -s^2 - 0.157947 s - 0.006237 + 0.000107/s + O(s^-2) (I. G. Gochev, Phys. Rev. B 47, 1096 (1993),
  DOI 10.1103/PhysRevB.47.1096), which at s = 1 gives -2.328154 per site (two bonds per site; our arithmetic, not a
  printed number).
