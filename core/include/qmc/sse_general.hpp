// General directed-loop SSE (stage S7): any spin model whose terms act on one or two sites, any spin S per site,
// sign-free after a pi rotation about the local z axis on some set of sites. The model comes from a spin_model/1
// explicit-form document (the shared model file; docs/spec.md of the spin_model package), read by read_spin_model().
//
// Decomposition. Every term is c O_1 O_2 ... (single-site spin operators, rightmost acting first). The terms on the same
// pair of sites {i, j} sum to one bond matrix H_ij; the terms on one site i sum to H_i, which is shared equally by the
// z_i bonds that contain i (H_ij += H_i / z_i), or becomes a one-site vertex when z_i = 0. A term on three or more
// sites is refused with the reason (vertices act on one or two sites; multi-site terms such as ring exchange or
// scalar chirality are outside this engine).
// Each bond matrix must be Hermitian on its own.
//
// Gauge and sign certificate (per bond, as the SSE needs it). A pi rotation about local z on the sites with g_s = 1
// multiplies the element of a transition that changes the level q_s (m_s = q_s - S_s) by dq_s by (-1)^(sum g_s dq_s).
// Each non-zero off-diagonal element must become real and <= 0: one parity equation over GF(2) per element, solved by
// a union-find with parities (sites plus a ground node for single-site parities). Refused with the reason: complex
// elements; elements of both signs within one bond in one parity class (they depend on the other spin); a positive
// element that no rotation changes (even level changes on every site); a frustrated cycle of equations (named by its
// sites and elements, e.g. the triangles of a triangular antiferromagnet).
//
// Vertices. Legs 0..ns-1 below the operator (sites of the bond in order), ns..2ns-1 above; state index s = below +
// D * above with below = q_0 + d_0 q_1 (D = d_0 d_1). Weights W(s) = <above| C_b - H_b |below> in the gauged basis:
// diagonal C_b - H_diag >= eps_b, off-diagonal -H >= 0. H = shift - sum_b (C_b - H_b), shift = sum_b C_b + constant.
//
// Directed loops for any S. The loop head carries a change delta = +-1 of the level. Entering leg e of a vertex in
// state s with delta_e gives the intermediate state u = s + delta_e @ e; the exit (x, delta_x) leads to s' = u + delta_x @ x.
// All (s, e, delta_e) with the same u form one linked set; its elements t = u + delta @ y are the states reachable
// from u (W(t) > 0). Detailed balance W(t_i) P(i -> j) = W(t_j) P(j -> i) holds for the symmetric matrix A_ij =
// overlap of interval i, shifted by half the total weight S, with interval j, when the weights are laid end to end on
// a circle of length S: row sums w_i, and the bounce A_ii = max(0, 2 w_i - S), the least any solution allows. For two
// or three elements this is the usual unique solution. The loop starts at a uniformly chosen leg with delta = +-1
// (probability 1/2 each, no loop if the level leaves [0, 2S]); the start leaves a defect on its link, and the loop
// closes when the head makes the two ends of that link equal again (for S >= 1 it may pass the defect first).
// Open loops. A closed loop changes two legs per visit (or one leg by 2), so for S = 1/2 the parity of a vertex's summed
// leg levels never changes, and a vertex of an odd-change term (S^x, S^x S^z, ...) can never appear. When some vertex type
// has such states, half of the loops are open: the head is born at a uniformly chosen vertex (state s -> s + delta @ x)
// and dies at a vertex whose linked set allows it (s -> u = s + delta_e @ e). The linked set of u then also holds u
// itself (weight W(u)); its symmetric solution (the same half-shift allocation) gives the birth, pass and death
// probabilities with detailed balance, and the uniform choice of the birth vertex matches the reverse loop's.
// eps auto (per vertex type): scale = spread of the diagonal of H_b + largest |off-diagonal|; the smallest eps in
// scale x {0.1 .. 4} that minimises the summed bounce weight of the linked sets, then raised along that list until no
// (s, e, delta) bounces with probability > 0.25.
//
// Estimators (obs_names()): n, n2 (C = (<n^2> - <n>^2 - <n>) / N), E = (shift - n / beta) / N, M = sum m_i / N at
// tau = 0, M2 = (1/n) sum_p M_p^2 / N (equal time, M_p = sum m_i after operator p), Xz = beta / (n (n + 1))
// [(sum_p M_p)^2 + sum_p M_p^2] / N (Kubo; chiz = <Xz> - beta N <M>^2); with a pattern w_i (default: (-1)^g_i when the
// gauge is not trivial) Ms, Ms2, Xs the same for M_s = sum w_i m_i; with sectors (U(1) models only, total S^z
// conserved) w<m> = 1[M_tot = m] and nw<m> = n 1[M_tot = m], so that the energy of sector m is
// (shift - <nw<m>> / (<w<m>> beta)) / N (sector energies; the gap of a field-split pair of sectors).
#pragma once
#include <array>
#include <complex>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

#include "qmc/rng.hpp"
#include "qmc/sse_core.hpp"
#include "qmc/sse_xxz.hpp"

namespace qmc {

// op codes of a factor
enum GOp : int { G_ID = 0, G_SZ = 1, G_SP = 2, G_SM = 3, G_SX = 4, G_SY = 5 };

struct GTerm {
    std::complex<double> c;
    std::vector<std::pair<int, int>> ops;     // (op code, site) in written order (the rightmost factor acts first)
    bool hc = false;                          // the Hermitian conjugate is added
};

// A model in explicit form (spin_model/1): N sites, 2S per site, product terms, constant.
struct GModel {
    int N = 0;
    std::vector<int> twoS;
    std::vector<GTerm> terms;
    std::complex<double> constant = 0.0;
    std::string name, energy_unit;
    std::string spin_model_hash;              // meta.spin_model_hash when the writer recorded it (qmc_suite.spinmodel)
    std::string term_text(size_t t) const;    // "c Sp_0 Sm_1" for messages
};

// Raised when the engine cannot treat a model; what() lists every reason (one per line).
struct GsseRefusal : std::runtime_error {
    explicit GsseRefusal(const std::string& m) : std::runtime_error(m) {}
};

// Reads a spin_model/1 explicit-form document (JSON text). Refuses the lattice form, "bc": "infinite", shortcut terms
// (exchange, field, single_ion, chirality) and unknown keys, with the reason: expand such files with spin_model first
// (python -m qmc_suite.spinmodel explicit <file>).
GModel read_spin_model(const std::string& json_text);

struct GBond { std::array<int, 2> s{-1, -1}; int ns = 0, type = 0; };

struct GVertexType {
    int ns = 2, nleg = 4, D = 4, nstate = 16;
    std::array<int, 2> d{2, 2};               // local dimension of the bond's sites
    std::array<int, 4> stride{}, ldim{};      // per leg: stride in the state index and dimension
    std::vector<std::complex<double>> H;      // gauged bond matrix <above|H|below>, D x D, row-major (above, below)
    std::vector<double> W;                    // weight per state (0: not allowed)
    std::vector<double> Pc;                   // cumulative exit probabilities, [((s nleg + e) 2 + dir) 2 nleg + x 2 + dir']
    // open-loop tables (models with odd level changes): the linked set of u also holds u itself (the head dies here, or
    // is born here). Pd: as Pc with a last exit 2 nleg = death; Pb[s (2 nleg + 1) + x]: birth from state s, last = none
    std::vector<double> Pd, Pb;
    bool odd = false;                         // some allowed state changes the summed level by an odd number
    double C = 0, eps = 0, Wmax = 0, scale = 0;
    double bounce_weight = 0, max_bounce = 0;
    int nbonds = 0;
    int leg_value(int s, int l) const { return (s / stride[l]) % ldim[l]; }
};

class GsseTables {
public:
    // eps < 0: auto per type. pattern: "gauge" ((-1)^g_i when the gauge is not trivial, else none), "none", or
    // explicit weights via set_pattern(). Throws GsseRefusal with every reason the model cannot be run.
    GsseTables(const GModel& m, double eps = -1.0, const std::string& pattern = "gauge");
    int N = 0;
    std::vector<int> twoS;
    std::vector<GBond> bonds;
    std::vector<GVertexType> types;
    std::vector<int> gauge;                   // 0/1 per site: pi rotation about local z
    std::vector<int> nbonds_site;
    std::vector<double> pattern;              // weights of M_s (empty: not measured)
    std::vector<double> sectors;              // total S^z values recorded as w<m>, nw<m> (U(1) models only)
    double shift = 0, constant = 0, Lambda = 0, eps_arg = -1;
    int64_t Amax = 1;                         // op code = 1 + bond * Amax + above index
    bool u1 = true;                           // every bond conserves total S^z
    bool has_odd = false;                     // some vertex changes the summed level by an odd number: open loops needed
    int max_twoS = 1;
    Alias alias;
    std::vector<int32_t> alias_bond;
    std::string model_name, spin_model_hash;
    std::string gauge_text;

    void set_pattern(const std::vector<double>& w);
    void set_sectors(const std::vector<double>& m);   // throws unless u1
    std::vector<std::string> obs_names() const;
    std::string summary() const;
    std::string vertex_report() const;
    std::string canonical() const;            // compiled bonds and types (the engine model hash is its FNV-1a)
    std::string hash() const;
    static std::string sector_name(double m);
};

class SseGeneral {
public:
    SseGeneral(const GsseTables& t, double beta);
    const GsseTables* T;
    double beta;
    std::vector<uint8_t> q;                   // |alpha(0)>: level per site, m = q - S
    std::vector<int64_t> ops;                 // 0 identity, else 1 + b Amax + above
    int64_t n = 0;
    int64_t nloops = 1;
    bool adapt = true;
    double loop_cap = 1e4;                    // a loop longer than loop_cap (4 n + 100) visits is undone (flag loop-aborts)
    LoopAdapt adapt_state;                    // nloops adaptation; a loop undone by the hang guard is left out of it
    double long_ratio = 4;                    // loops longer than 2n lower nloops at most this many times below what
                                              // they would give counted at 2n visits each (LoopAdapt, second form)
    uint64_t grow_events = 0, loops = 0, loop_steps = 0, bounces = 0, aborts = 0, sweeps = 0, nostart = 0;

    void randomize(Rng& r, int64_t cutoff = 64);
    void sweep(Rng& r, bool allow_grow = true);
    void measure(std::vector<double>& out) const;   // obs_names() order, from the last sweep
    std::string check() const;                       // structural self-test; empty = OK
    void reset_stats() { grow_events = loops = loop_steps = bounces = aborts = sweeps = nostart = 0; }
    void swap_config(SseGeneral& o) { q.swap(o.q); ops.swap(o.ops); std::swap(n, o.n); }
    // entries the loop undo record can hold: at most 2 (n + 64), n the longest string so far (diagnostic)
    size_t undo_capacity() const { return undo_.capacity(); }

private:
    void diagonal(Rng& r);
    void close_links();
    void loop_update(Rng& r);
    void write_back(Rng& r);
    int bond_index_below(int b) const;        // local index of the current levels on bond b's sites
    std::vector<uint8_t> cur_;                // propagated levels during the diagonal pass
    std::vector<int32_t> vb_, vs_, vt_;       // per vertex: bond, state index, type
    std::vector<int64_t> vpos_;               // per vertex: slot in ops
    std::vector<int64_t> link_, first_, last_;
    std::vector<std::pair<int64_t, int32_t>> undo_;   // one loop's (vertex, state before the visit), for the hang guard
    std::vector<uint64_t> undo_mark_;         // per vertex: the compacted loop record (undo_epoch_) that holds it
    uint64_t undo_epoch_ = 0;
    // Kubo and equal-time sums of the last write-back
    double sM_ = 0, sM2_ = 0, sMs_ = 0, sMs2_ = 0, M0_ = 0, Ms0_ = 0;
};

}  // namespace qmc
