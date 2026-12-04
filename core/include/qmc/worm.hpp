// Continuous-time worm QMC for spin-1/2 models in the S^z basis: plain worm, transverse-field nodes and pyrochlore
// hexagon ring-flip moves, on the library's model layer.
//
// Models (qmc/model.hpp, physical amplitudes; sign-free after the model's gauge g_i):
//   zz  J S^z_i S^z_j,   hz h S^z_i,   hop -t (S+_i S-_j + h.c.) with t g_i g_j >= 0,   hx -lam (S+_i + S-_i) with
//   lam g_i >= 0. Loop terms are refused. Objects on the same pair of sites are merged (amplitudes add).
// Hard-core bosons n = S^z + 1/2: the diagonal energy is U = sum_b J_b n_i n_j - sum_i mu_i n_i + E_c with
//   mu_i = sum_{b at i} J_b / 2 - h_i and E_c = sum_b J_b / 4 - sum_i h_i / 2 + constant
// (pyrochlore XXZ: mu = 3 Jzz, E_c / N = 0.75 Jzz).
//
// Representation: world lines in continuous imaginary time, S^z basis. The diagonal energy is
// integrated exactly; each kink (hop) carries t, each field node (single-site flip) carries lam. Updates
// (Prokof'ev-Svistunov-Tupitsyn type): worm creation and closing, heat-bath shift of the head, kink insertion and
// removal at the head (jump / unjump), head-tail swap; with field nodes, park (the two worm ends become two field
// nodes) and unpark (a random raising and a random lowering field node become the ends). Every time proposal is an
// exact heat-bath draw from the piecewise-exponential weight, so no time step or cutoff enters. With G-sector weight
// eta per labelled worm, detailed balance gives
//   create: A = min(1, eta N beta p_close / (1 - p_unpark) * Omega),  jump: A = min(1, t_ij z_i p_rem / (2 p_jump) Omega)
//   park:   A = min(1, lam_a lam_b / eta * 2 p_unpark / (p_park nF^2)),  nF = field nodes after parking
// (Omega = the heat bath's normalization; z_i = number of hop neighbours of the head's site), and the inverses.
//
// Hexagon moves (pyrochlore, `hex_rate` > 0): after each Z-sector step, with probability hex_rate, a
// ring flip of a random hexagon is inserted, removed or shifted as a whole cluster of three hops (comments in
// worm.cpp). They need a uniform hop amplitude.
//
// World-line flips (`lineflip_rate` > 0): after each Z-sector step (and hexagon move), with probability lineflip_rate,
// the whole world line of a random site is flipped (n -> 1 - n at every time; its field nodes swap raising and
// lowering), accepted with min(1, exp(-dS)). Sites carrying a kink are skipped (counted as blocked). The proposal is
// symmetric and the field nodes keep their weights, so detailed balance holds. Without them a site with no transverse
// field and no hop partner (e.g. lam_i = 0 at J+- = 0) is reached by the worm only through a worm that wraps the whole
// time circle; the flip is a direct move for it.
//
// Field-node moves (`fieldmove_rate` r > 0): after each Z-sector step (and hexagon move, line flip), floor(r) moves plus
// one more with probability r - floor(r), each one of three with equal probability:
//   pair insert: a random field site s (lam_s > 0; nfs of them), a uniform time tau0, a direction d; a length x by heat
//     bath on the interval up to the next event of s in direction d (the whole circle if s has none; as create); two
//     field nodes at tau0 and tau0 + d x flip the segment between them. A = min(1, lam_s^2 nfs beta Omega / (nF + 2)).
//   pair remove: a random field node a and a direction d; if the next node b of its site in direction d is a field node,
//     both go: A = min(1, nF / (lam_s^2 nfs beta Omega')), Omega' that of the insertion (s, t_a, d) that restores them.
//   node shift: a random field node moves by heat bath between its two neighbouring events (as shift for the head).
// The labelled moves (s, tau0, d, x) and (a, d) are inverse one to one, so detailed balance holds move by move. Without
// them the number of field nodes changes only through create + park and unpark + close, whose rate falls with eta: with
// many field nodes (large lam_i beta on a fraction of the sites) the worm alone relaxes them over 10^4+ sweeps.
//
// Projected magnetization (WormSpec::mw non-empty): at nmeas fixed steps of every sweep (equally spaced, the last one
// at the end of the sweep), if the configuration is in the Z sector, the time averages
//   Sbar_i = (1/beta) int_0^beta S^z_i(tau) dtau,  Mbar = sum_i mw_i Sbar_i / mnorm
// are added up with Mbar^2, e = E/N and Mbar e, and the per-site Sbar of each group. With H containing -h sum_i mw_i
// S^z_i: <M> = <Mbar>, dM/dh = beta mnorm (<Mbar^2> - <Mbar>^2) (Kubo; time averages make it exact for operators that
// do not commute with H), dM/dT = beta^2 N (<Mbar e> - <Mbar><e>). Fixed step positions (independent of the state)
// keep the Z-sector average unbiased; no random numbers are drawn.
//
// Estimators (Z sector, every step; per site): E = (S - n_kinks - n_field) / beta + E_c, C = beta^2 (<E^2> - <E>^2)
// - <n_kinks + n_field>, <X> / N with X = sum_i (S+_i + S-_i): (1/N) sum over field nodes of 1 / (beta lam_site)
// (per-site lam). G sector: the transverse Green's functions
//   G_ij = int_0^beta dtau <S+_i(tau) S-_j + S-_i(tau) S+_j>,
//   P(b+ at i, b at j) / P(Z) = 2 eta beta int_0^beta dtau <S+_i(tau) S-_j(0)> (gauge sign g_i g_j),
// where the factor 2 is an easy one to miss: head and tail are labelled ends, so each physical configuration is sampled
// twice (tests/python/test_worm.py::test_trap_g_factor_two). Group pairs: G<a>_<b> = (1/N) sum_{i in a, j in b} G_ij;
// pyrochlore Gs, Gc, chiE = 4 Gs + 12 Gc, chi111 = (4/3)(Gs - Gc), as SseXxz.
//
// Replica exchange (qmc/pt.hpp): in the Z sector a configuration with n events (kinks and field nodes) has weight
// (beta)^n exp(-beta Ubar) in scaled time, Ubar = S / beta, so the swap of a (beta_a) and b (beta_b) has log ratio
//   (n_a - n_b) log(beta_b / beta_a) + (beta_a - beta_b)(Ubar_a - Ubar_b)
// and is done by rescaling all event times (set_beta). A pair with a worm open is not swapped.
#pragma once
#include <array>
#include <cmath>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

#include "qmc/lattice.hpp"
#include "qmc/model.hpp"
#include "qmc/rng.hpp"

namespace qmc {

struct WormHex {
    std::array<int, 6> s{};                       // cyclic order
    std::array<std::array<int, 2>, 6> out{};      // out[i]: the other two sites of the tetrahedron of edge (s[i], s[i+1])
};

// What a worm run measures and which cluster moves it may use.
struct WormSpec {
    std::vector<int> group;                       // per site (sublattice); G<a>_<b> per group pair
    std::vector<std::string> group_names;
    bool pyrochlore = false;                      // Gs, Gc, chiE, chi111 (needs 4 sublattice groups)
    std::vector<WormHex> hexes;                   // usable hexagons (pyrochlore, hexagons = true)
    int hex_rejected = 0;                         // hexagons whose tetrahedra or outside sites coincide (small clusters)
    std::vector<int8_t> ordered;                  // pyrochlore: the ordered ice state (S^z sign per site)
    // projected magnetization Mbar = sum_i mw_i Sbar_i / mnorm and per-group Sbar (empty mw: not measured)
    std::vector<double> mw;
    double mnorm = 1.0;
    int nmeas = 4;                                // measurement points per sweep (at most steps)
};
// groups = sublattices; for the pyrochlore also the hexagons (6-site cycles whose 6 tetrahedra and 6 + 12 sites are
// distinct) when hexagons = true.
WormSpec worm_spec(const Cluster& c, bool hexagons = false);
// One group, no hexagons (any model on n sites, e.g. built by hand in Python).
WormSpec worm_spec_plain(int n);

class WormTables {
public:
    WormTables(const Model& m, const WormSpec& spec);
    int N = 0, ngroup = 1;
    std::vector<int> zoff, znb;                   // zz neighbours (CSR over sites), merged per pair
    std::vector<double> zJ;
    std::vector<int> hoff, hnb;                   // hop neighbours with t' = t g_i g_j > 0
    std::vector<double> ht;
    std::vector<double> mu, lam;                  // lam: gauged transverse field lam_i g_i (>= 0)
    std::vector<int> gauge;
    double e_const = 0, escale = 1;               // E_c; energy scale for the eta start (max |J|, t, lam)
    bool has_hop = false, has_field = false;
    double hex_t = 0, hex_kappa = 1;              // uniform hop amplitude (0: not uniform, hexagon moves refused)
    WormSpec spec;
    std::vector<int> group_size;
    std::string model_hash;

    double t_of(int i, int j) const;              // gauged hop amplitude of the pair (0 if none)
    std::vector<std::string> obs_names() const;   // raw per-sweep observables (bins.jsonl)
    std::string summary() const;
};

// Per-sweep accumulator: sums over the steps of one sweep (the program divides by the number of steps).
struct WormAcc {
    double nZ = 0, sE = 0, sE2 = 0, sK = 0, sX = 0, nG = 0;
    std::vector<double> cG;                       // ngroup^2: (group of the b+ end) * ngroup + group of the b end
    // projected magnetization (WormSpec::mw): measurement points in Z, sums of Mbar, Mbar^2, e, Mbar e, per-group Sbar
    double mZ = 0, mM = 0, mM2 = 0, mE = 0, mME = 0;
    std::vector<double> mSz;
    void clear(int ng) {
        nZ = sE = sE2 = sK = sX = nG = 0; cG.assign(ng * ng, 0.0);
        mZ = mM = mM2 = mE = mME = 0; mSz.assign(ng, 0.0);
    }
};

class Worm {
public:
    enum { KINK = 0, WORM = 1, FIELD = 2 };
    struct Node { double t; int site, type, partner, prev, next, nafter; };

    Worm(const WormTables& t, double beta);
    const WormTables* T;
    int N;
    double beta, eta = 1.0;
    double p_shift = 0.25, p_jump = 0.25, p_rem = 0.25, p_close = 0.15, p_park = 0.0, p_unpark = 0.0;
    double hex_rate = 0.0;
    double lineflip_rate = 0.0;
    double fieldmove_rate = 0.0;

    // configuration
    std::vector<Node> nd;
    std::vector<int> freel, first, cnt, fidx, flist;
    std::vector<uint8_t> nempty, init_occ;        // occupation of sites without events; the start state
    std::vector<int> fl[2];                       // field nodes: [0] raising (occupied after), [1] lowering
    bool inG = false;
    int head = -1, tail = -1;
    int64_t nk = 0;
    double S = 0.0;                               // int_0^beta U(tau) dtau without E_c
    double xsum = 0.0;                            // sum over field nodes of 1 / lam_site
    // statistics: create close shift jump unjump swap unpark park; hexagon insert remove shift
    uint64_t att[8] = {0}, acc[8] = {0}, hatt[3] = {0}, hacc[3] = {0}, hblk[3] = {0};
    uint64_t latt = 0, lacc = 0, lblk = 0;        // world-line flips: attempted, accepted, blocked by a kink
    uint64_t fatt[3] = {0}, facc[3] = {0};        // field-node moves: pair insert, pair remove, node shift

    void init(const std::vector<uint8_t>& occ);   // Z sector, no events, occupation occ (1 = up)
    void set_beta(double b);                      // rescale every event time (order kept), recompute S
    void step(Rng& r);                            // one worm update
    void hex_move(Rng& r);                        // one hexagon move (Z sector only)
    void line_flip(Rng& r);                       // one world-line flip of a random site (Z sector only)
    void field_move(Rng& r);                      // one field-node move: pair insert, pair remove or shift (Z only)
    // steps worm updates, each followed (in Z, with probability hex_rate) by a hexagon move; accumulates if acc
    void run(Rng& r, int64_t steps, WormAcc* acc);
    // the raw per-sweep observables (WormTables::obs_names order) of one sweep of `steps` updates accumulated in A
    void sample(const WormAcc& A, int64_t steps, std::vector<double>& out) const;
    int nfield() const { return (int)(fl[0].size() + fl[1].size()); }
    int64_t n_events() const { return nk + nfield(); }
    int occ(int s, double tau) const { return cnt[s] == 0 ? nempty[s] : nd[find_pred(s, tau, false)].nafter; }
    double energy() const { return (S - (double)n_events()) / beta + T->e_const; }    // Z sector
    std::string check() const;                    // structural self-test, empty = OK
    double compute_S() const;
    // sum of S^z at tau = 0 and the overlap with the start state (q0, the freezing diagnostic)
    std::pair<double, double> tau0_stats() const;
    // time average (1/beta) int_0^beta S^z_s(tau) dtau of every site (Z sector)
    void sbar(std::vector<double>& out) const;
    void reset_stats();
    void set_probabilities();                     // move mix (with or without field nodes)

private:
    struct BP { double d, dU; };
    struct HB { std::vector<double> start, len, rate, a, logI; double logOmega = 0.0; };
    HB hb_;
    std::vector<BP> bp_;
    // event lists
    int newnode();
    void freenode(int i) { freel.push_back(i); }
    int ftype(int x) const { return nd[x].nafter == 1 ? 0 : 1; }
    void field_add(int x);
    void field_del(int x);
    void field_retype(int x) { const double xs = xsum; field_del(x); field_add(x); xsum = xs; }   // same site: X unchanged
    double distUp(double from, double to) const { double d = to - from; if (d <= 0) d += beta; return d; }
    double distDir(double from, double to, int dir) const { return dir > 0 ? distUp(from, to) : distUp(to, from); }
    double wrapT(double x) const;
    int find_pred(int s, double tau, bool strict) const;
    void list_insert(int x);
    void list_remove(int x);
    void move_time(int x, double newt);
    // heat bath
    void build_hb(int s, double tau0, int dir, double Lmax, int sg);
    double hb_logw(double x) const;
    double hb_sample(Rng& r, double& logw);
    double bound_dist(int s, double tau0, int dir) const;
    // moves
    void create(Rng& r);
    void close(Rng& r);
    void shift(Rng& r);
    void jump(Rng& r);
    void unjump(Rng& r);
    void unpark(Rng& r);
    void park(Rng& r);
    static int rdir(Rng& r) { return (r() >> 63) ? 1 : -1; }
    // hexagon moves (per-site mu and per-bond J)
    struct HEv { double t; int q, p, edge, hi, x; };
    struct HexMv { int q1, q2, from, to, a1, a2, b1, b2; };
    struct HexMod { std::vector<int> flip; std::vector<HexMv> mv; };
    std::vector<int> hpos_, evmark_;
    std::vector<char> amark_;
    std::vector<HEv> hev_;
    std::vector<double> hex_scales_;
    std::vector<std::pair<double, int>> la_a_, la_b_;
    void hex_setup();
    std::vector<int> lf_site_ = std::vector<int>(1);
    std::vector<double> sbar_;
    std::vector<int> fsites_;                     // sites with lam > 0 (pair insertions)
    void field_insert(Rng& r);
    void field_remove(Rng& r);
    void field_shift(Rng& r);
    void flip_line(int s);
    void measure_m(WormAcc* a);
    double log_pmix(double x) const;
    double draw_pmix(Rng& r) { return -hex_scales_[r.below(hex_scales_.size())] * std::log(r.uniform_pos()); }
    double overlap_int(const std::vector<std::pair<double, int>>& a, const std::vector<std::pair<double, int>>& b) const;
    double local_action(const std::vector<int>& A);
    void steps_of(int s, std::vector<std::pair<double, int>>& out) const;
    void hex_gather(const WormHex& h);
    bool hex_triple(int a, int b, int c) const;
    int hex_pos(double tau) const;
    bool hex_down(double tau, int lo[3], int& nb) const;
    bool hex_up(double tau, int up[3], int& na) const;
    bool hex_rule(double tau, int lo[3], int up[3], std::vector<int>& inter) const;
    bool hex_pairs(const std::vector<int>& inter, std::vector<std::array<int, 2>>& pr);
    int hex_xbar(const WormHex& h, int i, int x) const;
    bool hex_build_mod(const WormHex& h, const std::vector<std::array<int, 2>>& pr, HexMod& m);
    void hex_apply_mod(const HexMod& m, bool fwd);
    std::vector<int> hex_sites(const WormHex& h, const HexMod& m) const;
    int hex_add_kink(double t, int a, int b, int na, int nb);
    void hex_del_kink(int q);
    double hex_logq(double x1, double x2, double ysum) const;
    void hex_insert(Rng& r, const WormHex& h, double tau);
    void hex_remove(const WormHex& h, double tau, Rng& r);
    void hex_shift(Rng& r, const WormHex& h, double tau);
};

}  // namespace qmc
