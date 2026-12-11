// Stochastic series expansion with directed loops for U(1) spin-1/2 models: zz, hz and hop
// terms on any lattice, sign-free after the model's gauge (hop amplitude t g_i g_j >= 0). Syljuåsen and Sandvik,
// PRE 66, 046701 (2002).
//
// Bond operators: every zz/hop object pair on the same two sites is one bond b (hop objects keep their own image, so
// that windings are right on small clusters). H = shift - sum_b H_b with
//   H_b = (C_b - E_b) + t'_b (S+_i S-_j + h.c.),   E_b = J S^z_i S^z_j + (h_i / z_i) S^z_i + (h_j / z_j) S^z_j,
// t'_b = t_b g_i g_j >= 0, z_i = number of bonds of site i, C_b = max E_b + eps_b, shift = sum C_b + constant.
// Vertex legs: 0, 1 below (sites i, j), 2, 3 above; leg state s = bit l is the spin on leg l (1 = up).
//
// Directed loops: the 3-vertex linked sets of every (vertex, entrance) are solved for the symmetric solution with
// the least bounce (max(0, w1 - w2 - w3) on the largest weight; zero otherwise), per distinct bond type. eps < 0
// ("auto") picks, per type, the smallest eps >= 0.1 (spread of the diagonal energies + t) that minimises the summed
// bounce weight of its linked sets (convex piecewise linear in eps, so a kink or the floor), then raises it until no
// (vertex, entrance) bounces with probability > 0.25 (at most 4 (spread + t)). Both rules matter: eps = 0 leaves some
// diagonal vertices at zero weight, which is not ergodic on graphs with odd cycles; and in the spin-ice regime a
// small eps makes the loops' Green's function estimator heavy-tailed (docs/sse_xxz.md). The loop number per sweep is adapted while adapt = true (target:
// 2 n vertex visits per sweep on average, LoopAdapt below) and frozen otherwise; the cutoff M grows as in SseIsing
// (sse_core.hpp).
//
// Estimators (measure(), obs_names()): E (time-averaged diagonal energy + off-diagonal -n_od / beta, per site), En
// (-n / beta + shift, per site), n and n^2 (C = <n^2> - <n>^2 - <n>), M = sum S^z / N and M2 = (sum S^z)^2 / N
// (chi_u = beta (<M2> - N <M>^2)), Ss = M_s^2 / N and chis (Kubo integral of M_s, per site) for a staggering pattern,
// rhos = <|D|^2> / (dim beta N) and W2 = sum_a W_a^2 from the winding vector D (sum of the hop displacements of the
// transported up spins; W_a = integer windings), the S^z correlations Czz<a>_<b> = (1/N) sum_{i in a, j in b} <S^z_i
// S^z_j>, and the transverse Green's functions from the directed loops (below), G<a>_<b> = (1/N) sum_{i in a, j in b}
// G_ij with G_ij = int_0^beta dtau <S+_i(tau) S-_j + S-_i(tau) S+_j> (the worm's convention, no factor 1/2), chix =
// (1/4N) sum_ij G_ij; for the pyrochlore Gs, Gc, chiE = 4 Gs + 12 Gc, chi111 = (4/3)(Gs - Gc) as in qmc/worm.hpp.
//
// Green's function estimator (derived in docs/sse_xxz.md, checked against ED in tests/python/test_sse_xxz.py): an
// open loop with its tail on link l_t (site i) and head on link l_h (site j) is an S+/S- pair inserted on those two
// links; a link between the operators at sequence positions a < b covers g = b - a of the n + 1 gaps (the wrap link
// n - a + b + 1). With the loop started at a uniformly chosen leg of the 4n, each open state is visited with
// frequency W/(4n), so per loop
//   G_ij = 2 n beta / ((n + 1)(n + 2)) <sum_{visits with tail on i, head on j} g_i g_j (g_t g_h + c_th)>
//          + delta_ij beta / ((n + 1)(n + 2)) sum_{links l of i} g_l (g_l + 1),
// c_th = number of gaps the two links share, g_i g_j the gauge signs; the last term is both ends on one link.
#pragma once
#include <array>
#include <cstdint>
#include <string>
#include <vector>

#include "qmc/lattice.hpp"
#include "qmc/model.hpp"
#include "qmc/rng.hpp"
#include "qmc/sse_core.hpp"

namespace qmc {

// What is measured besides E and C. Empty vectors take defaults: one group "all"; no staggering; no winding;
// no class-resolved correlations.
struct XxzMeasure {
    std::vector<int> group;                   // per site: group (sublattice) for Czz and G
    std::vector<std::string> group_names;
    std::vector<double> stagger;              // per site weight of M_s = sum st_i S^z_i; empty: not measured
    std::vector<Vec3> hop_disp;               // per hop object in model order: r_j - r_i of that bond image
    std::array<Vec3, 3> super{};              // superlattice vectors (rows), for the integer windings W_a
    int dim = 0;                              // spatial dimension (rho_s); 0: no winding estimator
    std::vector<int32_t> pair_class;          // N*N: class of the ordered pair (i, j); empty: no class correlations
    int nclass = 0;
    bool pyrochlore = false;                  // add Gs, Gc, chiE, chi111 (needs the 4 sublattice groups)
};

struct XxzBond { int i, j, type; Vec3 d; };

struct XxzVertexType {
    double J = 0, t = 0, hi = 0, hj = 0;      // zz, gauged hop t' >= 0, field shares on sites i and j
    double eps = 0, C = 0, Wmax = 0;
    std::array<double, 16> W{};               // vertex weight by leg state (0: not allowed)
    std::array<std::array<std::array<double, 4>, 4>, 16> P{};   // P[s][e][x]: exit probability
    std::array<std::array<std::array<double, 4>, 4>, 16> Pc{};  // cumulative, last nonzero exit forced to 1
    double bounce_weight = 0;                 // summed bounce weight of the linked sets (what eps auto minimises)
    double max_bounce = 0;                    // largest bounce probability of any (s, e)
};

class XxzTables {
public:
    // eps < 0: auto (per type). Throws for hx/loop terms, a sign problem, or an hz site in no bond.
    XxzTables(const Model& m, const XxzMeasure& meas, double eps = -1.0);
    int N = 0, nsub = 1;
    std::vector<XxzBond> bonds;
    std::vector<XxzVertexType> types;
    std::vector<int> gauge;                   // +-1 per site
    std::vector<double> hz;                   // hz amplitude per site
    std::vector<std::vector<std::pair<int, double>>> nbr;   // per site: (k, J) over zz objects
    std::vector<int> nbonds_site;
    double shift = 0, constant = 0, Lambda = 0, eps_arg = -1;
    Alias alias;
    std::vector<int32_t> alias_code;
    XxzMeasure meas;
    std::vector<int> group_size;
    std::vector<double> class_size;
    std::array<Vec3, 3> super_inv{};
    bool has_stagger = false, has_winding = false, has_classes = false;

    int32_t code(int b, int od) const { return 1 + 2 * b + od; }
    std::vector<std::string> obs_names() const;
    std::string summary() const;
    std::string vertex_report() const;       // per type: parameters, eps, weights, bounce probabilities
};

// Loops per sweep while thermalizing (SseXxz::adapt): nloops = 2 / phi, phi = the mean number of vertex visits per
// loop per operator, as a ratio of discounted sums over the adapting sweeps so far. At adapting sweep s the sums keep
// a factor 1 - 2/s of their old value, so sweep j weighs (j - 1) j / ((s - 1) s): the newest third of the sweeps
// dominates and the short loops of the first sweeps (string still filling) fade. A sweep with a long loop adds its
// whole length at once, so nloops drops at once; nloops rises by at most 2 nloops + 1 per sweep. A loop phase undone
// by the hang guard counts with the visits it made, so it lowers nloops too.
// Earlier builds set nloops halfway to (that sweep's own visits -> 2n). That follows the typical sweep, not the mean,
// and can drop by at most a factor 2 per sweep while it can rise without bound: with heavy-tailed loop lengths (rare
// loops of many n visits) the mean visits per sweep settled far above 2n (docs/sse_xxz.md, "Loops and the cutoff").
// SseGeneral uses the second form: it also passes `steps_capped`, the visits with each loop counted at most 2n, and
// the visits used are min(visits, long_ratio x capped). Loops longer than 2n then lower nloops at most long_ratio
// times below what they would give counted at 2n each. Without it a single loop of thousands of n visits, while the
// string was still filling, set nloops to 1; one loop per sweep could not equilibrate that configuration, which kept
// making such loops, and nloops stayed at 1 for the rest of thermalization (docs/sse_general.md, "Limits"). Where
// visits <= long_ratio x capped at every adapting sweep, the two forms give the same nloops.
struct LoopAdapt {
    double visits = 0, opsum = 0;             // discounted sums: vertex visits; loops started x n
    int64_t sweeps = 0;                       // adapting sweeps so far
    double capped = 0;                        // discounted sum of visits, each loop counted at most 2n (second form)
    // one adapting sweep: `started` loops on a string of n operators made `steps` visits; returns the new nloops
    int64_t update(int64_t nloops, uint64_t steps, int64_t started, int64_t n);
    int64_t update(int64_t nloops, uint64_t steps, uint64_t steps_capped, int64_t started, int64_t n, double long_ratio);
};

// Loop-length record for diagnostics (no effect on the simulation): loops and their visits in log2 bins of the
// loop length (bin b: 2^b <= length < 2^(b+1)), loop phases, their visits and the longest of each. Cleared by the
// caller (qmc-sse prints it with QMC_SSE_PROGRESS=<sweeps>).
struct LoopDiag {
    std::array<uint64_t, 64> count{}, vis{};
    uint64_t phases = 0, visits = 0, max_phase = 0, max_loop = 0;
    void clear() { *this = LoopDiag{}; }
};

// Seconds spent in the phases of sweep() while SseXxz::timing is on (diagnostics only, no effect on the simulation):
// diagonal update, cutoff growth, vertex list and links, same-link term of G, directed loops, and the rest (G sample,
// write-back). Cleared by the caller (qmc-sse prints them per sweep with QMC_SSE_PROGRESS=<sweeps>). Since the
// vertex list is built inside the diagonal pass, diag includes the vertex list
// and links, link is only the closing of the periodic links with the wrap term of G, and same is 0.
struct SweepTimes {
    double diag = 0, grow = 0, link = 0, same = 0, loop = 0, back = 0;
    void clear() { *this = SweepTimes{}; }
};

class SseXxz {
public:
    SseXxz(const XxzTables& t, double beta);
    const XxzTables* T;
    double beta;
    std::vector<uint8_t> spin;                // |alpha(0)>, 1 = up
    std::vector<int32_t> ops;                 // 0 identity, else 1 + 2 b + offdiag
    int64_t n = 0;
    int64_t nloops = 1;                       // directed loops per sweep
    bool adapt = true;                        // adapt nloops (thermalization only)
    double loop_cap = 1e4;                    // hang guard: a loop phase longer than loop_cap * (4n + 100) visits is
                                              // undone and counted in aborts (biases G: flagged "loop-aborts")
    LoopAdapt adapt_state;                    // state of the nloops adaptation (checkpointed by qmc-sse)
    LoopDiag diag;                            // loop-length record (diagnostics only)
    bool timing = false;                      // time the phases of sweep() into `times` (diagnostics only)
    SweepTimes times;
    uint64_t last_steps = 0;                  // vertex visits of the last loop phase (aborted ones included)
    // statistics since the last reset_stats()
    uint64_t grow_events = 0, loops = 0, loop_steps = 0, bounces = 0, aborts = 0, sweeps = 0;

    void randomize(Rng& r, int64_t cutoff = 64);
    // Empty string of length 1.25 beta (shift - E_d) + 100, E_d = the diagonal energy of the current spins: the first
    // diagonal update then fills it at about the equilibrium density, so a cold start (e.g. an ice state) is not
    // melted by the many sweeps of cutoff growth from a short string.
    void presize();
    void sweep(Rng& r, bool allow_grow = true);
    void measure(std::vector<double>& out) const;         // values in obs_names() order (G from the last sweep)
    void corr(std::vector<double>& g, std::vector<double>& czz) const;   // class-resolved G_ij and <S^z S^z>
    void swap_config(SseXxz& o) { spin.swap(o.spin); ops.swap(o.ops); std::swap(n, o.n); }
    std::string check() const;                            // structural self-test; empty = OK
    void reset_stats() { grow_events = loops = loop_steps = bounces = aborts = sweeps = 0; }
    // the Green's function sample of the last sweep (G<a>_<b> matrix, row-major, and classes); exposed for tests
    std::vector<double> gsub, gcls;

private:
    struct BondSites { int32_t i, j, type; };   // compact copy of T->bonds for the inner loops
    struct DiagPass;                          // sse_diagonal policy that also builds the vertex list
    void close_links();
    void loop_update(Rng& r);
    void write_back(Rng& r);
    std::vector<BondSites> bs_;
    // Vertex list of the current sweep, in string order (vertex v = the v-th operator; leg 4 v + l), built during the
    // diagonal update. Buffers only grow (capacity >= the cutoff); entries [0, n) are valid.
    std::vector<int32_t> vb_;                 // per vertex: bond
    std::vector<int64_t> vpos_;               // per vertex: slot in ops
    std::vector<int64_t> link_, first_, last_;   // per leg: the linked leg; per site: its first and last leg
    std::vector<uint8_t> vleg_, vsave_;       // per vertex: leg state; copy for undoing an aborted loop phase
    std::vector<double> same_;                // per site: sum over its links of g (g + 1)
    std::vector<double> graw_sub_, graw_cls_;
};

// Gauge that makes every hop sign-free (t g_i g_j >= 0), by a breadth-first search over the hop graph. Sets
// m.gauge and returns true if one exists (always for unfrustrated signs, e.g. bipartite antiferromagnets); false
// (and m unchanged) if the hop signs are frustrated.
bool find_gauge(Model& m);

// Measurement spec for a cluster: sublattice groups, a staggering pattern for bipartite lattices (chain and square:
// (-1)^(sum of cell coordinates), honeycomb: (-1)^sublattice; none otherwise), the superlattice for windings, and
// translation classes of pairs (class = sub_i * N + j', j' = j translated with i to cell 0; skipped if N > max_corr_n).
// hop_disp is copied in (one per hop object, model order).
XxzMeasure xxz_measure(const Cluster& c, const std::vector<Vec3>& hop_disp, int max_corr_n = 1024);
// Hop displacements: for xxz(c, shell, ...) the bond images of c.bonds(shell); for any other model the minimum image.
std::vector<Vec3> bond_displacements(const Cluster& c, int shell);
std::vector<Vec3> min_image_displacements(const Cluster& c, const Model& m);
// For pyrochlore_xxz(c, ...): the bond images of the tetrahedron bonds in its object order (up tetrahedra: b_nu - b_mu,
// down: b_mu - b_nu), exact on every cluster (on small ones a pair of sites is joined by two images and the minimum
// image would be wrong).
std::vector<Vec3> pyrochlore_bond_displacements(const Cluster& c);

}  // namespace qmc
