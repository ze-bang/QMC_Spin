// Directed-loop SSE for U(1) spin-1/2 models: see qmc/sse_xxz.hpp for the representation, the vertex solution and
// the estimators; the Green's function estimator is derived in docs/sse_xxz.md.
#include "qmc/sse_xxz.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <deque>
#include <map>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <tuple>

namespace qmc {

namespace {

// Allowed U(1) leg states of a bond vertex: diagonal (s2 = s0, s3 = s1) and, with hopping, the two off-diagonal
// ones (s0 != s1, s2 = !s0, s3 = !s1).
bool is_diag(int s) { return ((s >> 2) & 3) == (s & 3); }
bool is_offdiag(int s) { return (s & 1) != ((s >> 1) & 1) && ((s >> 2) & 3) == ((~s) & 3); }

// Symmetric A (outcome x -> y flow), row sums w, minimal trace: bounce max(0, w1 - w2 - w3) on the largest weight.
double solve_set(const std::array<double, 4>& w, std::array<std::array<double, 4>, 4>& A) {
    for (auto& r : A) r.fill(0.0);
    std::vector<int> k;
    for (int x = 0; x < 4; ++x) if (w[x] > 0) k.push_back(x);
    std::stable_sort(k.begin(), k.end(), [&](int a, int b) { return w[a] > w[b]; });
    if (k.empty()) return 0;
    if (k.size() == 1) { A[k[0]][k[0]] = w[k[0]]; return w[k[0]]; }
    if (k.size() == 2) {
        const int a = k[0], b = k[1];
        A[a][b] = A[b][a] = w[b];
        A[a][a] = w[a] - w[b];
        return A[a][a];
    }
    if (k.size() == 3) {
        const int a = k[0], b = k[1], c = k[2];
        const double w1 = w[a], w2 = w[b], w3 = w[c];
        if (w1 >= w2 + w3) {
            A[a][a] = w1 - w2 - w3;
            A[a][b] = A[b][a] = w2;
            A[a][c] = A[c][a] = w3;
            return A[a][a];
        }
        A[a][b] = A[b][a] = 0.5 * (w1 + w2 - w3);
        A[a][c] = A[c][a] = 0.5 * (w1 + w3 - w2);
        A[b][c] = A[c][b] = 0.5 * (w2 + w3 - w1);
        return 0;
    }
    throw std::logic_error("directed-loop linked set with 4 outcomes (not a U(1) spin-1/2 bond vertex)");
}

struct TypeKey {
    double J, t, hi, hj;
    bool operator<(const TypeKey& o) const { return std::tie(J, t, hi, hj) < std::tie(o.J, o.t, o.hi, o.hj); }
};

double diag_energy(const XxzVertexType& ty, int s) {
    const double a = (s & 1) ? 0.5 : -0.5, b = (s >> 1 & 1) ? 0.5 : -0.5;
    return ty.J * a * b + ty.hi * a + ty.hj * b;
}

// weights of every allowed state at a given eps
void fill_weights(XxzVertexType& ty, double eps) {
    double emax = -1e300;
    for (int s = 0; s < 16; ++s) if (is_diag(s)) emax = std::max(emax, diag_energy(ty, s));
    ty.eps = eps;
    ty.C = emax + eps;
    ty.W.fill(0.0);
    ty.Wmax = 0;
    for (int s = 0; s < 16; ++s) {
        if (is_diag(s)) { ty.W[s] = std::max(0.0, ty.C - diag_energy(ty, s)); ty.Wmax = std::max(ty.Wmax, ty.W[s]); }
        else if (is_offdiag(s)) ty.W[s] = ty.t;
    }
}

bool allowed(const XxzVertexType& ty, int s) { return is_diag(s) || (is_offdiag(s) && ty.t > 0); }

// every linked set (outcome states of one (state, entrance)), each once; states of zero weight included
std::vector<std::array<int, 4>> linked_sets(const XxzVertexType& ty) {
    std::vector<std::array<int, 4>> sets;
    std::array<std::array<bool, 4>, 16> done{};
    for (int s = 0; s < 16; ++s) {
        if (!allowed(ty, s)) continue;
        for (int e = 0; e < 4; ++e) {
            if (done[s][e]) continue;
            std::array<int, 4> sx;
            for (int x = 0; x < 4; ++x) {
                sx[x] = x == e ? s : (s ^ (1 << e) ^ (1 << x));
                if (!allowed(ty, sx[x])) sx[x] = -1;
                else done[sx[x]][x] = true;
            }
            sets.push_back(sx);
        }
    }
    return sets;
}

double total_bounce(const XxzVertexType& ty, const std::vector<std::array<int, 4>>& sets) {
    double tot = 0;
    std::array<std::array<double, 4>, 4> A;
    for (const auto& sx : sets) {
        std::array<double, 4> w{};
        for (int x = 0; x < 4; ++x) w[x] = sx[x] < 0 ? 0.0 : ty.W[sx[x]];
        tot += solve_set(w, A);
    }
    return tot;
}

void solve_type(XxzVertexType& ty, double eps_arg) {
    const auto sets = linked_sets(ty);
    double eps = eps_arg;
    if (eps < 0) {
        // auto: the smallest eps >= floor minimising the summed bounce weight (convex piecewise linear: its kinks are
        // the zeros of w_a - w_b - w_c). The floor keeps every allowed diagonal vertex at positive weight: with
        // eps = 0 the parallel (antiferromagnetic zz) or antiparallel (ferromagnetic) vertices have weight 0, and on
        // graphs with odd cycles the sampling is then not ergodic (a single tetrahedron, J = 1, t = 0.5, T = 1:
        // <n> 37 sigma below exact; tests/python/test_sse_xxz.py::test_eps_floor_odd_cycles).
        XxzVertexType t0 = ty, t1 = ty;
        fill_weights(t0, 0.0);
        fill_weights(t1, 1.0);
        double spread = 0;
        for (int s = 0; s < 16; ++s) if (is_diag(s)) spread = std::max(spread, t0.W[s]);
        const double floor = 0.1 * (spread + ty.t);
        std::vector<double> cand = {floor};
        for (const auto& sx : sets)
            for (int a = 0; a < 4; ++a) {
                if (sx[a] < 0) continue;
                double al = t0.W[sx[a]], be = t1.W[sx[a]] - t0.W[sx[a]];
                for (int b = 0; b < 4; ++b)
                    if (b != a && sx[b] >= 0) { al -= t0.W[sx[b]]; be -= t1.W[sx[b]] - t0.W[sx[b]]; }
                if (std::abs(be) > 1e-300) {
                    const double e = -al / be;
                    if (e > floor && std::isfinite(e)) cand.push_back(e);
                }
            }
        std::sort(cand.begin(), cand.end());
        double best = 1e300, beste = floor;
        for (double e : cand) {
            XxzVertexType tt = ty;
            fill_weights(tt, e);
            if (!(tt.Wmax > 0)) continue;
            const double b = total_bounce(tt, sets);
            if (b < best - 1e-12 * std::max(1.0, std::abs(best))) { best = b; beste = e; }
        }
        eps = beste;
        // then raise eps until no (vertex, entrance) bounces with probability > 0.25 (bisection; the largest bounce
        // probability does not increase with eps), at most 4 (spread + t). In the spin-ice regime the bounce weight is
        // flat in eps (Jzz/2 - J+-), so the first rule alone stays at the floor, where rare very long loops make the
        // Green's function estimator heavy-tailed (16-site pyrochlore, J+- = 0.04, T = 0.05: G error 7x larger and E
        // not equilibrated, against eps ~ 1-2; docs/sse_xxz.md).
        auto maxb = [&](double e) {
            XxzVertexType tt = ty;
            fill_weights(tt, e);
            double mb = 0;
            std::array<std::array<double, 4>, 4> A;
            for (const auto& sx : sets) {
                std::array<double, 4> w{};
                for (int x = 0; x < 4; ++x) w[x] = sx[x] < 0 ? 0.0 : tt.W[sx[x]];
                solve_set(w, A);
                for (int x = 0; x < 4; ++x) if (w[x] > 0) mb = std::max(mb, A[x][x] / w[x]);
            }
            return mb;
        };
        const double cap = std::max(eps, 4 * (spread + ty.t)), target = 0.25;
        if (maxb(eps) > target) {
            if (maxb(cap) > target) eps = cap;
            else {
                double lo = eps, hi = cap;
                for (int it = 0; it < 60; ++it) { const double mid = 0.5 * (lo + hi); (maxb(mid) > target ? lo : hi) = mid; }
                eps = hi;
            }
        }
    }
    fill_weights(ty, eps);
    if (!(ty.Wmax > 0) && ty.t > 0)
        throw std::invalid_argument("bond with hopping but zero diagonal weights: give eps > 0");
    ty.bounce_weight = 0;
    ty.max_bounce = 0;
    for (auto& a : ty.P) for (auto& b : a) b.fill(0.0);
    std::array<std::array<double, 4>, 4> A;
    for (const auto& sx : sets) {
        std::array<double, 4> w{};
        for (int x = 0; x < 4; ++x) w[x] = sx[x] < 0 ? 0.0 : ty.W[sx[x]];
        ty.bounce_weight += solve_set(w, A);
        for (int x = 0; x < 4; ++x) {
            if (!(w[x] > 0)) continue;
            for (int y = 0; y < 4; ++y) ty.P[sx[x]][x][y] = A[x][y] / w[x];
            ty.max_bounce = std::max(ty.max_bounce, A[x][x] / w[x]);
        }
    }
    for (int s = 0; s < 16; ++s)
        for (int e = 0; e < 4; ++e) {
            double c = 0;
            int last = -1;
            for (int x = 0; x < 4; ++x) { c += ty.P[s][e][x]; ty.Pc[s][e][x] = c; if (ty.P[s][e][x] > 0) last = x; }
            if (last >= 0) for (int x = last; x < 4; ++x) ty.Pc[s][e][x] = 1.0;
        }
}

std::array<Vec3, 3> inv3(const std::array<Vec3, 3>& a) {
    const double det = a[0][0] * (a[1][1] * a[2][2] - a[1][2] * a[2][1]) - a[0][1] * (a[1][0] * a[2][2] - a[1][2] * a[2][0]) +
                       a[0][2] * (a[1][0] * a[2][1] - a[1][1] * a[2][0]);
    if (std::abs(det) < 1e-300) throw std::invalid_argument("singular superlattice");
    std::array<Vec3, 3> r;
    r[0][0] = (a[1][1] * a[2][2] - a[1][2] * a[2][1]) / det;
    r[0][1] = (a[0][2] * a[2][1] - a[0][1] * a[2][2]) / det;
    r[0][2] = (a[0][1] * a[1][2] - a[0][2] * a[1][1]) / det;
    r[1][0] = (a[1][2] * a[2][0] - a[1][0] * a[2][2]) / det;
    r[1][1] = (a[0][0] * a[2][2] - a[0][2] * a[2][0]) / det;
    r[1][2] = (a[0][2] * a[1][0] - a[0][0] * a[1][2]) / det;
    r[2][0] = (a[1][0] * a[2][1] - a[1][1] * a[2][0]) / det;
    r[2][1] = (a[0][1] * a[2][0] - a[0][0] * a[2][1]) / det;
    r[2][2] = (a[0][0] * a[1][1] - a[0][1] * a[1][0]) / det;
    return r;
}

}  // namespace

// ---------------------------------------------------------------------------------------------------------------
XxzTables::XxzTables(const Model& m, const XxzMeasure& ms, double eps_in) : N(m.n), eps_arg(eps_in), meas(ms) {
    if (m.hilbert != "full")
        throw std::invalid_argument("the directed-loop SSE samples the full S^z basis (hilbert='" + m.hilbert + "' is not supported)");
    for (const Term& t : m.terms) {
        if (t.kind == "hx")
            throw std::invalid_argument("hx (transverse field) terms are not in the directed-loop SSE; use the worm "
                                        "(Worm / qmc-worm), or SseIsing / qmc-tfim for zz, hz, hx models");
        if (t.kind == "loop") throw std::invalid_argument("loop terms are not supported by the directed-loop SSE");
    }
    const auto bad = m.sign_problems();
    if (!bad.empty()) {
        std::string s = "sign problem: the directed-loop SSE needs every hop to be sign-free after the gauge (t g_i g_j >= 0):";
        for (auto& b : bad) s += " " + b + ";";
        throw std::invalid_argument(s + " (find_gauge() gives the gauge of an unfrustrated model)");
    }
    gauge.assign(N, 1);
    for (int i = 0; i < N; ++i) gauge[i] = m.g(i);
    constant = m.constant;
    hz.assign(N, 0.0);
    nbr.assign(N, {});
    // bonds: each zz or hop object joins the first bond on the same pair that lacks its kind
    struct Raw { int i, j; double J, t; Vec3 d; bool hasJ, hasT; };
    std::vector<Raw> raw;
    std::map<std::pair<int, int>, std::vector<int>> by_pair;
    size_t nhop = 0;
    for (const Term& t : m.terms) if (t.kind == "hop") nhop += t.sites.size();
    if (!meas.hop_disp.empty() && meas.hop_disp.size() != nhop)
        throw std::invalid_argument("XxzMeasure.hop_disp needs one displacement per hop object");
    size_t hk = 0;
    for (const Term& t : m.terms) {
        for (size_t o = 0; o < t.sites.size(); ++o) {
            const auto& s = t.sites[o];
            if (t.kind == "hz") { hz[s[0]] += t.amp[o]; continue; }
            if (t.kind != "zz" && t.kind != "hop") continue;
            if (s[0] == s[1]) throw std::invalid_argument(t.kind + " on one site");
            const bool isJ = t.kind == "zz";
            Vec3 d{0, 0, 0};
            if (!isJ && !meas.hop_disp.empty()) d = meas.hop_disp[hk];
            if (!isJ) ++hk;
            if (isJ && t.amp[o] == 0) continue;
            const auto key = std::make_pair(std::min(s[0], s[1]), std::max(s[0], s[1]));
            int found = -1;
            for (int b : by_pair[key]) if (isJ ? !raw[b].hasJ : !raw[b].hasT) { found = b; break; }
            if (found < 0) {
                found = (int)raw.size();
                raw.push_back({s[0], s[1], 0.0, 0.0, {0, 0, 0}, false, false});
                by_pair[key].push_back(found);
            }
            Raw& r = raw[found];
            const bool same = r.i == s[0];
            if (isJ) { r.J = t.amp[o]; r.hasJ = true; nbr[s[0]].push_back({s[1], t.amp[o]}); nbr[s[1]].push_back({s[0], t.amp[o]}); }
            else {
                r.t = t.amp[o] * gauge[s[0]] * gauge[s[1]];
                r.hasT = true;
                r.d = same ? d : Vec3{-d[0], -d[1], -d[2]};
            }
        }
    }
    nbonds_site.assign(N, 0);
    for (const Raw& r : raw) { ++nbonds_site[r.i]; ++nbonds_site[r.j]; }
    for (int i = 0; i < N; ++i)
        if (hz[i] != 0 && nbonds_site[i] == 0)
            throw std::invalid_argument("site " + std::to_string(i) + " has a field but no bond (the SSE shares fields onto bonds)");
    std::map<TypeKey, int> tix;
    shift = constant;
    for (const Raw& r : raw) {
        const TypeKey k{r.J, r.t, hz[r.i] / nbonds_site[r.i], hz[r.j] / nbonds_site[r.j]};
        auto it = tix.find(k);
        int ty;
        if (it == tix.end()) {
            XxzVertexType v;
            v.J = k.J; v.t = k.t; v.hi = k.hi; v.hj = k.hj;
            solve_type(v, eps_arg);
            ty = (int)types.size();
            types.push_back(v);
            tix[k] = ty;
        } else ty = it->second;
        bonds.push_back({r.i, r.j, ty, r.d});
        shift += types[ty].C;
    }
    std::vector<double> aw;
    for (size_t b = 0; b < bonds.size(); ++b) {
        const double w = types[bonds[b].type].Wmax;
        if (w > 0) { aw.push_back(w); alias_code.push_back(code((int)b, 0)); }
    }
    Lambda = std::accumulate(aw.begin(), aw.end(), 0.0);
    alias.build(aw);

    // measurement spec
    if (meas.group.empty()) meas.group.assign(N, 0);
    if (meas.group_names.empty()) {
        int ng = 0;
        for (int g : meas.group) ng = std::max(ng, g + 1);
        for (int g = 0; g < ng; ++g) meas.group_names.push_back(ng == 1 ? "all" : std::to_string(g));
    }
    if ((int)meas.group.size() != N) throw std::invalid_argument("XxzMeasure.group: one entry per site");
    nsub = (int)meas.group_names.size();
    group_size.assign(nsub, 0);
    for (int g : meas.group) {
        if (g < 0 || g >= nsub) throw std::invalid_argument("XxzMeasure: group out of range");
        ++group_size[g];
    }
    has_stagger = !meas.stagger.empty();
    if (has_stagger && (int)meas.stagger.size() != N) throw std::invalid_argument("XxzMeasure.stagger: one entry per site");
    has_winding = meas.dim > 0 && !meas.hop_disp.empty();
    if (has_winding) super_inv = inv3(meas.super);
    has_classes = !meas.pair_class.empty();
    if (has_classes) {
        if ((int64_t)meas.pair_class.size() != int64_t(N) * N || meas.nclass <= 0) throw std::invalid_argument("XxzMeasure.pair_class: N*N entries and nclass > 0");
        class_size.assign(meas.nclass, 0.0);
        for (int32_t c : meas.pair_class) {
            if (c < 0 || c >= meas.nclass) throw std::invalid_argument("XxzMeasure.pair_class out of range");
            class_size[c] += 1;
        }
    }
    if (meas.pyrochlore && (nsub != 4 || group_size[0] != N / 4)) throw std::invalid_argument("pyrochlore estimators need the 4 sublattice groups");
}

std::vector<std::string> XxzTables::obs_names() const {
    std::vector<std::string> o = {"n", "n2", "E", "En", "M", "M2"};
    if (has_stagger) { o.push_back("Ss"); o.push_back("chis"); }
    if (has_winding) { o.push_back("rhos"); o.push_back("W2"); }
    o.push_back("chix");
    const auto& g = meas.group_names;
    for (int a = 0; a < nsub; ++a) for (int b = a; b < nsub; ++b) o.push_back("G" + g[a] + "_" + g[b]);
    for (int a = 0; a < nsub; ++a) for (int b = a; b < nsub; ++b) o.push_back("Czz" + g[a] + "_" + g[b]);
    if (meas.pyrochlore) for (const char* x : {"Gs", "Gc", "chiE", "chi111"}) o.push_back(x);
    return o;
}

std::string XxzTables::summary() const {
    double mb = 0;
    for (auto& t : types) mb = std::max(mb, t.max_bounce);
    char b[320];
    std::snprintf(b, sizeof b, "sse-xxz N=%d bonds=%zu types=%zu Lambda=%.10g shift=%.10g eps=%s max_bounce=%.4g winding=%d stagger=%d classes=%d",
                  N, bonds.size(), types.size(), Lambda, shift, eps_arg < 0 ? "auto" : std::to_string(eps_arg).c_str(), mb,
                  (int)has_winding, (int)has_stagger, has_classes ? meas.nclass : 0);
    return b;
}

std::string XxzTables::vertex_report() const {
    std::ostringstream o;
    static const char* nm[] = {"dd", "ud", "du", "uu"};
    for (size_t k = 0; k < types.size(); ++k) {
        const auto& t = types[k];
        o << "type " << k << ": J=" << t.J << " t=" << t.t << " hi=" << t.hi << " hj=" << t.hj << " eps=" << t.eps
          << " C=" << t.C << " bounce_weight=" << t.bounce_weight << " max_bounce=" << t.max_bounce << "\n";
        for (int s = 0; s < 16; ++s) {
            if (!(t.W[s] > 0)) continue;
            o << "  " << nm[s & 3] << "->" << nm[s >> 2] << " W=" << t.W[s] << " bounce(e=0..3)=";
            for (int e = 0; e < 4; ++e) o << (e ? "," : "") << t.P[s][e][e];
            o << "\n";
        }
    }
    return o.str();
}

// ---------------------------------------------------------------------------------------------------------------
SseXxz::SseXxz(const XxzTables& t, double b) : T(&t), beta(b) {
    spin.assign(t.N, 0);
    ops.assign(64, 0);
    gsub.assign(t.nsub * t.nsub, 0.0);
    if (t.has_classes) gcls.assign(t.meas.nclass, 0.0);
}

void SseXxz::randomize(Rng& r, int64_t cutoff) {
    for (auto& s : spin) s = (uint8_t)r.below(2);
    ops.assign(std::max<int64_t>(cutoff, 16), 0);
    n = 0;
}

void SseXxz::presize() {
    const XxzTables& t = *T;
    double Hd = 0;
    for (int i = 0; i < t.N; ++i) {
        const double si = spin[i] ? 0.5 : -0.5;
        Hd += t.hz[i] * si;
        for (const auto& [k, J] : t.nbr[i]) if (k > i) Hd += J * si * (spin[k] ? 0.5 : -0.5);
    }
    const double nexp = std::max(0.0, beta * (t.shift - t.constant - Hd));
    ops.assign(int64_t(1.25 * nexp) + 100, 0);
    n = 0;
}

namespace {
struct XxzDiag {
    const XxzTables& t;
    std::vector<uint8_t>& spin;
    bool offdiag(int32_t op) const { return (op - 1) & 1; }
    void propagate(int32_t op) { const auto& b = t.bonds[(op - 1) >> 1]; spin[b.i] ^= 1; spin[b.j] ^= 1; }
    bool accept(int32_t code, Rng& r) {
        const auto& b = t.bonds[(code - 1) >> 1];
        const auto& ty = t.types[b.type];
        const int s = spin[b.i] | (spin[b.j] << 1);
        return r.uniform() * ty.Wmax < ty.W[s | (s << 2)];
    }
};
}  // namespace

void SseXxz::build_vertices() {
    const XxzTables& t = *T;
    const int N = t.N;
    vb_.resize(n);
    vpos_.resize(n);
    vleg_.resize(n);
    link_.resize((size_t)n * 4);
    first_.assign(N, -1);
    last_.assign(N, -1);
    std::vector<uint8_t> cur = spin;
    int64_t v = 0;
    for (int64_t p = 0; p < (int64_t)ops.size(); ++p) {
        const int32_t op = ops[p];
        if (!op) continue;
        const int b = (op - 1) >> 1, od = (op - 1) & 1;
        const int i = t.bonds[b].i, j = t.bonds[b].j;
        int s = cur[i] | (cur[j] << 1);
        if (od) { cur[i] ^= 1; cur[j] ^= 1; }
        s |= (cur[i] << 2) | (cur[j] << 3);
        vleg_[v] = (uint8_t)s;
        vb_[v] = b;
        vpos_[v] = p;
        const int64_t base = v * 4;
        for (int k = 0; k < 2; ++k) {
            const int site = k ? j : i;
            const int64_t lo = base + k, hi = base + 2 + k;
            if (last_[site] >= 0) { link_[last_[site]] = lo; link_[lo] = last_[site]; }
            else first_[site] = lo;
            last_[site] = hi;
        }
        ++v;
    }
    for (int i = 0; i < N; ++i)
        if (first_[i] >= 0) { link_[first_[i]] = last_[i]; link_[last_[i]] = first_[i]; }
    // same-link term of G_ii: sum over the links of site i of g (g + 1)
    same_.assign(N, 0.0);
    for (int i = 0; i < N; ++i) {
        if (first_[i] < 0) { same_[i] = double(n + 1) * double(n + 2); continue; }
        int64_t leg = first_[i];
        double s = 0;
        do {
            const int64_t a = leg >> 2, up = leg + 2, nxt = link_[up], b = nxt >> 2;
            const double g = b > a ? double(b - a) : double(n - a + b + 1);
            s += g * (g + 1);
            leg = nxt;
        } while (leg != first_[i]);
        same_[i] = s;
    }
}

void SseXxz::loop_update(Rng& r) {
    const XxzTables& t = *T;
    const int N = t.N, S = t.nsub;
    const int64_t nleg = 4 * n, m = n + 1;
    graw_sub_.assign(S * S, 0.0);
    if (t.has_classes) graw_cls_.assign(t.meas.nclass, 0.0);
    if (n == 0) return;
    vsave_ = vleg_;
    const uint64_t cap = uint64_t(loop_cap * double(nleg + 100));
    uint64_t steps = 0, bnc = 0;
    auto leg_site = [&](int64_t L) { const auto& b = t.bonds[vb_[L >> 2]]; return (L & 1) ? b.j : b.i; };
    // gap interval [s, s + g) (cyclic, m = n + 1 gaps) of the link that contains leg L
    auto link_gaps = [&](int64_t L, int64_t& s, int64_t& g) {
        const int64_t v = L >> 2, o = link_[L] >> 2;
        const int64_t a = (L & 3) < 2 ? o : v, b = (L & 3) < 2 ? v : o;
        s = a + 1;
        g = b > a ? b - a : n - a + b + 1;
    };
    auto ov = [](int64_t a0, int64_t a1, int64_t b0, int64_t b1) { return std::max<int64_t>(0, std::min(a1, b1) - std::max(a0, b0)); };
    bool aborted = false;
    int64_t done = 0;
    for (int64_t L = 0; L < nloops && !aborted; ++L) {
        const int64_t e0 = (int64_t)r.below((uint64_t)nleg);
        const int st = leg_site(e0), gt = t.gauge[st], subt = t.meas.group[st];
        int64_t ts, tg;
        link_gaps(e0, ts, tg);
        const int32_t* cls_row = t.has_classes ? &t.meas.pair_class[(size_t)st * N] : nullptr;
        int64_t j = e0;
        while (true) {
            const int64_t v = j >> 2;
            const int l = int(j & 3);
            const auto& ty = t.types[t.bonds[vb_[v]].type];
            const int s = vleg_[v];
            const double u = r.uniform();
            const auto& Pc = ty.Pc[s][l];
            int x = 0;
            while (x < 3 && u >= Pc[x]) ++x;
            vleg_[v] = uint8_t(s ^ (1 << l) ^ (1 << x));
            ++steps;
            if (x == l) ++bnc;
            const int64_t k = (v << 2) | x;
            if (k == e0) break;
            j = link_[k];
            if (j == e0) break;
            // open state: tail on the link of e0, head on the link of j
            const int sh = leg_site(j);
            int64_t hs, hg;
            link_gaps(j, hs, hg);
            double w = double(tg) * double(hg);
            if (sh != st) w += double(ov(ts, ts + tg, hs, hs + hg) + ov(ts, ts + tg, hs + m, hs + m + hg) + ov(ts + m, ts + m + tg, hs, hs + hg));
            w *= gt * t.gauge[sh];
            graw_sub_[subt * S + t.meas.group[sh]] += w;
            if (cls_row) graw_cls_[cls_row[sh]] += w;
            if (steps > cap) { aborted = true; break; }
        }
        ++done;
    }
    loop_steps += steps;
    bounces += bnc;
    loops += done;
    if (aborted) {                        // undo the whole loop phase of this sweep; no G sample from it
        vleg_ = vsave_;
        ++aborts;
        std::fill(graw_sub_.begin(), graw_sub_.end(), 0.0);
        std::fill(graw_cls_.begin(), graw_cls_.end(), 0.0);
        done = 0;
    }
    if (adapt && steps > 0 && !aborted) {
        const double target = 2.0 * double(n);
        const double want = double(nloops) * target / double(steps);
        nloops = std::max<int64_t>(1, (nloops + (int64_t)std::llround(want)) / 2);
    }
    // normalise to the per-loop estimator
    const double f = done > 0 ? 2.0 * double(n) * beta / (double(n + 1) * double(n + 2)) / double(done) : 0.0;
    for (auto& x : graw_sub_) x *= f;
    for (auto& x : graw_cls_) x *= f;
}

void SseXxz::write_back(Rng& r) {
    const XxzTables& t = *T;
    for (int64_t v = 0; v < n; ++v) ops[vpos_[v]] = t.code(vb_[v], is_diag(vleg_[v]) ? 0 : 1);
    for (int i = 0; i < t.N; ++i) {
        if (first_[i] < 0) { spin[i] = (uint8_t)r.below(2); continue; }
        spin[i] = (vleg_[first_[i] >> 2] >> (first_[i] & 3)) & 1;
    }
}

void SseXxz::sweep(Rng& r, bool allow_grow) {
    const XxzTables& t = *T;
    XxzDiag pol{t, spin};
    sse_diagonal(ops, n, beta * t.Lambda, t.alias, t.alias_code, r, pol);
    if (allow_grow)
        if (const int64_t len = sse_cutoff_target((int64_t)ops.size(), n)) { sse_grow(ops, n, len, r); ++grow_events; }
    build_vertices();
    loop_update(r);
    // Green's function sample of this sweep: loop part + same-link part, (1/N) per sublattice pair, per class size
    const int S = t.nsub, N = t.N;
    const double fs = beta / (double(n + 1) * double(n + 2));
    std::vector<double> gs = graw_sub_;
    gs.resize(S * S, 0.0);
    for (int i = 0; i < N; ++i) gs[t.meas.group[i] * (S + 1)] += fs * same_[i];
    for (int k = 0; k < S * S; ++k) gsub[k] = gs[k] / N;
    if (t.has_classes) {
        std::vector<double> gc = graw_cls_;
        gc.resize(t.meas.nclass, 0.0);
        for (int i = 0; i < N; ++i) gc[t.meas.pair_class[(size_t)i * N + i]] += fs * same_[i];
        for (int c = 0; c < t.meas.nclass; ++c) gcls[c] = gc[c] / t.class_size[c];
    }
    write_back(r);
    ++sweeps;
}

void SseXxz::measure(std::vector<double>& o) const {
    const XxzTables& t = *T;
    const int N = t.N, S = t.nsub;
    std::vector<uint8_t> c = spin;
    auto sz = [&](int i) { return c[i] ? 0.5 : -0.5; };
    double Hd = 0, M = 0, Ms = 0;
    std::vector<double> mg(S, 0.0);
    for (int i = 0; i < N; ++i) {
        M += sz(i);
        mg[t.meas.group[i]] += sz(i);
        Hd += t.hz[i] * sz(i);
        if (t.has_stagger) Ms += t.meas.stagger[i] * sz(i);
        for (const auto& [k, J] : t.nbr[i]) if (k > i) Hd += J * sz(i) * sz(k);
    }
    // multiple zz objects on one pair: nbr holds each object twice (once per end); the k > i rule counts it once
    double Hd_sum = 0, Ms_sum = 0, Ms2_sum = 0;
    Vec3 D{0, 0, 0};
    int64_t nod = 0;
    const double Ms0 = Ms;
    auto flip = [&](int i) {
        const double s = sz(i);
        double f = t.hz[i];
        for (const auto& [k, J] : t.nbr[i]) f += J * sz(k);
        Hd -= 2 * s * f;
        if (t.has_stagger) Ms -= 2 * s * t.meas.stagger[i];
        c[i] ^= 1;
    };
    if (n > 0) {
        for (int32_t op : ops) {
            if (!op) continue;
            Hd_sum += Hd;
            if (t.has_stagger) { Ms_sum += Ms; Ms2_sum += Ms * Ms; }
            if ((op - 1) & 1) {
                const auto& b = t.bonds[(op - 1) >> 1];
                const double sg = c[b.i] ? 1.0 : -1.0;            // up spin moves i -> j: +d
                for (int k = 0; k < 3; ++k) D[k] += sg * b.d[k];
                flip(b.i);
                flip(b.j);
                ++nod;
            }
        }
    }
    const double Hd_avg = n > 0 ? Hd_sum / double(n) : Hd;
    o.clear();
    o.push_back(double(n));
    o.push_back(double(n) * double(n));
    o.push_back((Hd_avg + t.constant - double(nod) / beta) / N);
    o.push_back((t.shift - double(n) / beta) / N);
    o.push_back(M / N);
    o.push_back(M * M / N);
    if (t.has_stagger) {
        o.push_back(Ms0 * Ms0 / N);
        o.push_back((n > 0 ? beta / (double(n) * double(n + 1)) * (Ms_sum * Ms_sum + Ms2_sum) : beta * Ms0 * Ms0) / N);
    }
    if (t.has_winding) {
        const double D2 = D[0] * D[0] + D[1] * D[1] + D[2] * D[2];
        double W2 = 0;
        for (int a = 0; a < 3; ++a) {
            double w = 0;
            for (int k = 0; k < 3; ++k) w += D[k] * t.super_inv[k][a];
            W2 += std::round(w) * std::round(w);
        }
        o.push_back(D2 / (t.meas.dim * beta * N));
        o.push_back(W2);
    }
    double gtot = 0;
    for (double g : gsub) gtot += g;
    o.push_back(0.25 * gtot);
    for (int a = 0; a < S; ++a) for (int b = a; b < S; ++b) o.push_back(0.5 * (gsub[a * S + b] + gsub[b * S + a]));
    std::vector<uint8_t> c0 = spin;
    std::vector<double> m0(S, 0.0);
    for (int i = 0; i < N; ++i) m0[t.meas.group[i]] += c0[i] ? 0.5 : -0.5;
    for (int a = 0; a < S; ++a) for (int b = a; b < S; ++b) o.push_back(m0[a] * m0[b] / N);
    if (t.meas.pyrochlore) {
        double gs = 0, gc = 0;
        for (int a = 0; a < 4; ++a) for (int b = 0; b < 4; ++b) (a == b ? gs : gc) += gsub[a * 4 + b];
        gs /= 4;
        gc /= 12;
        o.push_back(gs);
        o.push_back(gc);
        o.push_back(4 * gs + 12 * gc);
        o.push_back(4.0 / 3.0 * (gs - gc));
    }
}

void SseXxz::corr(std::vector<double>& g, std::vector<double>& czz) const {
    const XxzTables& t = *T;
    g = gcls;
    czz.assign(t.has_classes ? t.meas.nclass : 0, 0.0);
    if (!t.has_classes) return;
    const int N = t.N;
    for (int i = 0; i < N; ++i) {
        const double si = spin[i] ? 0.5 : -0.5;
        const int32_t* row = &t.meas.pair_class[(size_t)i * N];
        for (int j = 0; j < N; ++j) czz[row[j]] += si * (spin[j] ? 0.5 : -0.5);
    }
    for (int c = 0; c < t.meas.nclass; ++c) czz[c] /= t.class_size[c];
}

std::string SseXxz::check() const {
    const XxzTables& t = *T;
    std::vector<uint8_t> c = spin;
    int64_t cnt = 0;
    for (int32_t op : ops) {
        if (!op) continue;
        ++cnt;
        if (op < 0 || ((op - 1) >> 1) >= (int)t.bonds.size()) return "bad operator code";
        const auto& b = t.bonds[(op - 1) >> 1];
        const int od = (op - 1) & 1;
        int s = c[b.i] | (c[b.j] << 1);
        if (od) { c[b.i] ^= 1; c[b.j] ^= 1; }
        s |= (c[b.i] << 2) | (c[b.j] << 3);
        if (!(t.types[b.type].W[s] > 0)) return "operator with zero weight";
    }
    if (cnt != n) return "n does not match the operator string";
    if (c != spin) return "the operator string is not periodic";
    return "";
}

// ---------------------------------------------------------------------------------------------------------------
bool find_gauge(Model& m) {
    std::vector<std::vector<std::pair<int, int>>> adj(m.n);
    for (const Term& t : m.terms) {
        if (t.kind != "hop") continue;
        for (size_t o = 0; o < t.sites.size(); ++o) {
            if (t.amp[o] == 0) continue;
            const int sg = t.amp[o] > 0 ? 1 : -1;        // need g_i g_j = sign(t)
            adj[t.sites[o][0]].push_back({t.sites[o][1], sg});
            adj[t.sites[o][1]].push_back({t.sites[o][0], sg});
        }
    }
    std::vector<int> g(m.n, 0);
    for (int s0 = 0; s0 < m.n; ++s0) {
        if (g[s0]) continue;
        g[s0] = 1;
        std::deque<int> q{s0};
        while (!q.empty()) {
            const int i = q.front();
            q.pop_front();
            for (auto [j, sg] : adj[i]) {
                if (!g[j]) { g[j] = g[i] * sg; q.push_back(j); }
                else if (g[j] != g[i] * sg) return false;
            }
        }
    }
    bool trivial = true;
    for (int x : g) trivial = trivial && x == 1;
    m.gauge = trivial ? std::vector<int>{} : g;
    return true;
}

XxzMeasure xxz_measure(const Cluster& c, const std::vector<Vec3>& hop_disp, int max_corr_n) {
    XxzMeasure ms;
    const int N = c.n, nb = N / c.ncell;
    ms.group = c.sub;
    for (int b = 0; b < nb; ++b) ms.group_names.push_back(nb == 1 ? "all" : std::to_string(b));
    const std::string& L = c.uc.name;
    if (L == "chain" || L == "square") {
        bool ok = true;                                  // (-1)^(x+y) must be consistent on the torus
        for (int k = 0; k < c.uc.dim; ++k) {
            int s = 0;
            for (int q = 0; q < 3; ++q) s += c.M[k][q];
            ok = ok && s % 2 == 0;
        }
        if (ok) for (int i = 0; i < N; ++i) ms.stagger.push_back(((c.cell[i / nb][0] + c.cell[i / nb][1] + c.cell[i / nb][2]) % 2 + 2) % 2 ? -1.0 : 1.0);
    } else if (L == "honeycomb") {
        for (int i = 0; i < N; ++i) ms.stagger.push_back(c.sub[i] ? -1.0 : 1.0);
    }
    ms.hop_disp = hop_disp;
    for (int k = 0; k < 3; ++k)
        for (int q = 0; q < 3; ++q) {
            ms.super[k][q] = 0;
            for (int r = 0; r < 3; ++r) ms.super[k][q] += c.M[k][r] * c.uc.a[r][q];
        }
    ms.dim = hop_disp.empty() ? 0 : c.uc.dim;
    if (N <= max_corr_n) {
        ms.nclass = nb * N;
        ms.pair_class.resize((size_t)N * N);
        const IVec3 c0 = c.cell[0];
        for (int i = 0; i < N; ++i) {
            const IVec3 ci = c.cell[i / nb];
            for (int j = 0; j < N; ++j) {
                const IVec3 cj = c.cell[j / nb];
                const int jp = c.site({cj[0] - ci[0] + c0[0], cj[1] - ci[1] + c0[1], cj[2] - ci[2] + c0[2]}, c.sub[j]);
                ms.pair_class[(size_t)i * N + j] = c.sub[i] * N + jp;
            }
        }
    }
    ms.pyrochlore = c.is_pyrochlore();
    return ms;
}

std::vector<Vec3> bond_displacements(const Cluster& c, int shell) {
    std::vector<Vec3> d;
    for (const Bond& b : c.bonds(shell)) d.push_back(b.d);
    return d;
}

std::vector<Vec3> min_image_displacements(const Cluster& c, const Model& m) {
    std::vector<Vec3> d;
    for (const Term& t : m.terms) {
        if (t.kind != "hop") continue;
        for (const auto& s : t.sites) {
            Vec3 x;
            for (int k = 0; k < 3; ++k) x[k] = c.pos[s[1]][k] - c.pos[s[0]][k];
            d.push_back(c.min_image(x));
        }
    }
    return d;
}

std::vector<Vec3> pyrochlore_bond_displacements(const Cluster& c) {
    if (!c.is_pyrochlore()) throw std::invalid_argument("pyrochlore_bond_displacements needs a pyrochlore cluster");
    std::vector<Vec3> d;
    for (size_t t = 0; t < c.tets.size(); ++t) {
        const bool up = (int)t < c.ncell;
        for (int x = 0; x < 4; ++x)
            for (int y = x + 1; y < 4; ++y) {
                const int a = std::min(c.tets[t][x], c.tets[t][y]), b = std::max(c.tets[t][x], c.tets[t][y]);
                const auto& Ba = c.uc.basis[c.sub[a]];
                const auto& Bb = c.uc.basis[c.sub[b]];
                Vec3 v;
                for (int k = 0; k < 3; ++k) v[k] = up ? Bb[k] - Ba[k] : Ba[k] - Bb[k];
                d.push_back(v);
            }
    }
    return d;
}

}  // namespace qmc
