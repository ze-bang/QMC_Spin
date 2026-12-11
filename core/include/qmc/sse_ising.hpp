// Stochastic series expansion for Ising models in a transverse field: zz, hz and hx terms on any lattice
// (no S+S- hopping), e.g. the random-transverse-field Ising pyrochlore.
//
// Operators (all weights >= 0, so no sign problem for any amplitudes):
//   plaquette p (diagonal): W_p(sigma) = C_p - E_p(sigma), E_p = the zz bonds inside p plus a share of each hz term;
//   site constant (i):      w_i = |lam_i|;   site flip (i): w_i, i.e. lam_i (S+ + S-) after the gauge g_i = sign(lam_i).
//   H = -sum(ops) + shift, so E = -<n>/beta + shift and C = <n^2> - <n>^2 - <n>.
// Updates per sweep: diagonal update (alias table over all diagonal operators); line updates (every world-line
// segment between two site operators, and every world line without one, flipped with Metropolis); a multi-branch
// cluster update (clusters end at site operators; a plaquette vertex links all its legs, or, for 4-site plaquettes with
// tet_pairs, links them in two pairs chosen by a rule that depends only on the vertex's up-count class, which leaves
// every Ising-tetrahedron weight unchanged) with heat-bath acceptance R/(1+R) on the weight ratio (R = 1 without a
// longitudinal field, i.e. Swendsen-Wang). The pairing rule is a valid choice for any table, because the ratio is
// always applied; it only makes spin-ice clusters smaller. Replica exchange lives in the program (apps/qmc_tfim.cpp).
#pragma once
#include <array>
#include <cstdint>
#include <string>
#include <vector>

#include "qmc/model.hpp"
#include "qmc/rng.hpp"
#include "qmc/sse_core.hpp"

namespace qmc {

struct IsingPlaquette {
    std::vector<int> sites;               // distinct sites, slot l = sites[l]
    std::vector<double> E, W;             // 2^k entries, bit l of the index = slot l up (S^z = +1/2)
    double C = 0, Wmax = 0;
    int nzz = 0;                          // zz objects assigned to it
};

// What is measured besides n. Empty vectors take defaults: mw = 1 and mnorm = N; one group "all"; one zz class "zz"
// with cnorm = N.
struct IsingMeasure {
    std::vector<double> mw;               // M = sum_i mw_i S^z_i / mnorm
    double mnorm = 0;
    std::vector<int> group;               // per site: group (sublattice) for <S^z> and <S^x>
    std::vector<std::string> group_names;
    std::vector<int> zzclass;             // per zz object, in model order: class of its bond energy
    std::vector<std::string> class_names;
    double cnorm = 0;                     // bond-class energies are sum J <S^z S^z> / cnorm
};

struct ZZBond { int i, j; double J; int cls; };

class IsingTables {
public:
    // plaquettes: site groups (e.g. the pyrochlore tetrahedra) that take every zz bond inside them and an equal share
    // of each hz term of their sites. Empty: one plaquette per distinct zz pair. A zz pair in no plaquette gets its
    // own; a site with hz in no plaquette gets a one-site plaquette. eps >= 0 is added to every C_p.
    IsingTables(const Model& m, const std::vector<std::vector<int>>& plaquettes, const IsingMeasure& meas,
                double eps = 0.0, bool tet_pairs = true);
    int N = 0, kmax = 1, stride = 2;
    std::vector<IsingPlaquette> plaq;
    std::vector<double> lam, w, hz;       // signed hx amplitude (-lam (S+ + S-), Delta_i = 2 lam_i), |lam|, hz amplitude
    std::vector<ZZBond> zz;
    std::vector<std::vector<std::array<double, 3>>> nbr;   // per site: (j, J, class) over zz objects
    double shift = 0, Lambda = 0, eps = 0, constant = 0;
    bool tet_pairs = true;
    Alias alias;
    std::vector<int32_t> alias_code;
    IsingMeasure meas;
    std::vector<int> group_size;

    int32_t site_code(int i, int flip) const { return 1 + 2 * i + flip; }
    int32_t plaq_code(int p) const { return 1 + 2 * N + p; }
    bool is_site(int32_t code) const { return code <= 2 * N; }
    // n n2 E En M Mn E<class>... Sz<group>... Sx<group>... Ex<group>... Ex (see SseIsing::measure)
    std::vector<std::string> obs_names() const;
    std::string summary() const;                  // one line for logs and manifests
};

class SseIsing {
public:
    SseIsing(const IsingTables& t, double beta);
    const IsingTables* T;
    double beta;
    std::vector<uint8_t> spin;            // |alpha(0)>, 1 = up
    std::vector<int32_t> ops;             // operator string (0 = identity), length = cutoff
    int64_t n = 0;
    int updates = 3;                      // bit 0: line updates, bit 1: cluster update (tests switch them off)
    // statistics since the last reset_stats()
    uint64_t grow_events = 0, line_try = 0, line_acc = 0, clusters = 0, clusters_flipped = 0;
    double cluster_legs = 0;

    void randomize(Rng& r, int64_t cutoff = 64);
    void sweep(Rng& r, bool allow_grow = true);
    void measure(std::vector<double>& out) const;      // values in obs_names() order
    void swap_config(SseIsing& o) { spin.swap(o.spin); ops.swap(o.ops); std::swap(n, o.n); }
    std::string check() const;                          // structural self-test; empty = OK
    void reset_stats() { grow_events = line_try = line_acc = clusters = clusters_flipped = 0; cluster_legs = 0; }

private:
    void diagonal(Rng& r);
    void grow(int64_t len, Rng& r);
    void build_vertices();
    void line_updates(Rng& r);
    void cluster_update(Rng& r);
    void write_back(Rng& r);
    int kv(int v) const { return T->is_site(vop_[v]) ? 1 : (int)T->plaq[vop_[v] - 2 * T->N - 1].sites.size(); }
    // vertex list of the current sweep
    std::vector<int32_t> vop_;
    std::vector<int64_t> vpos_;
    std::vector<uint8_t> vbits_, g0_, vmask_, visited_, cur_;
    std::vector<int64_t> link_, first_, last_, stack_, wl_, term_;
    std::vector<int> sop_, touched_;
};

// Disorder: one transverse field Delta_i per site from (dist, parameters), stream Rng(disorder_seed, realization).
//   halflorentz: P(D) = 2W / [pi (D^2 + W^2)] on [0, cutoff] (renormalized), by inverse CDF
//   gauss:       D = mean + sigma * N(0, 1)   (Box-Muller, one normal per site; negative D is allowed: gauge)
//   box:         D uniform in [lo, hi)
//   delta:       D = value
struct DisorderSpec {
    std::string dist = "delta";
    double W = 1, cutoff = 0, mean = 0, sigma = 1, lo = 0, hi = 1, value = 0;
};
std::vector<double> draw_disorder(const DisorderSpec& d, int n, uint64_t disorder_seed, uint64_t realization);

// Local z axes of the pyrochlore sublattices (conventions.md): z_b points from the site into its up tetrahedron,
// z = (1,1,1), (1,-1,-1), (-1,1,-1), (-1,-1,1) over sqrt 3, so a [111] field has n.z = 1, -1/3, -1/3, -1/3.
std::array<double, 3> pyrochlore_local_z(int sub);

// Further-neighbour bonds of the pyrochlore (r_nn = nearest-neighbour distance), each (pair, image) once as in
// Cluster::bonds, so a cluster too small to hold every neighbour as a distinct site lists a pair once per image:
//   "J2":  shell 2, distance sqrt(3) r_nn, 12 per site (4 on each of the other three sublattices);
//   "J3a": shell 3, distance 2 r_nn, with a site at the midpoint (straight on along a chain of bonds), 6 per site;
//   "J3b": shell 3 with no site at the midpoint (across a hexagon), 6 per site.
// Shell-3 partners are on the site's own sublattice. The split is by the image's displacement d: J3a when d/2 is a
// nearest-neighbour displacement of the site.
std::vector<Bond> pyrochlore_further_bonds(const Cluster& c, const std::string& kind);

// Random-transverse-field Ising pyrochlore, energies in any unit (e.g. K):
//   H = Jzz sum_<ij> S^z_i S^z_j + J2 sum_<<ij>> S^z_i S^z_j + J3a sum_[ij]a S^z_i S^z_j + J3b sum_[ij]b S^z_i S^z_j
//       - h sum_i (n.z_i) S^z_i - sum_i Delta_i S^x_i,   n = field / |field|,
// nearest-neighbour bonds = the 6 pairs of every tetrahedron, further bonds from pyrochlore_further_bonds (all S^z
// along the local axes); Delta_i enters as hx with lam_i = Delta_i / 2. A further coupling that is 0 adds no term.
Model pyrochlore_rtfim(const Cluster& c, double Jzz, double h, std::array<double, 3> field, const std::vector<double>& delta,
                       double J2 = 0, double J3a = 0, double J3b = 0);
// Measurement spec for it: M = (4/N) sum (n.z_i) S^z_i (per tetrahedron, saturation 1), sublattice groups 0-3, bond
// classes "apex" (touching sublattice 0) and "kag", then "J2", "J3a", "J3b" for each of those couplings that is not 0
// (pass the model's values), all per tetrahedron (N/2 of them).
IsingMeasure pyrochlore_rtfim_measure(const Cluster& c, std::array<double, 3> field, double J2 = 0, double J3a = 0,
                                      double J3b = 0);

}  // namespace qmc
