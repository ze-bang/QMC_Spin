// General directed-loop SSE (qmc/sse_general.hpp).
#include "qmc/sse_general.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <deque>
#include <map>
#include <set>
#include <sstream>

#include "qmc/json.hpp"

namespace qmc {

namespace {

using cplx = std::complex<double>;
using CMat = std::vector<cplx>;   // square, row-major

std::string fmt(double x) {
    char b[40];
    std::snprintf(b, sizeof b, "%.6g", x);
    return b;
}
std::string fmtc(cplx c) {
    if (std::abs(c.imag()) <= 1e-15 * std::max(1.0, std::abs(c.real()))) return fmt(c.real());
    return "(" + fmt(c.real()) + (c.imag() < 0 ? "-" : "+") + fmt(std::abs(c.imag())) + "i)";
}
// m = q - S as a fraction
std::string mstr(int q, int twoS) {
    const int tm = 2 * q - twoS;
    if (tm % 2 == 0) return std::to_string(tm / 2);
    return std::to_string(tm) + "/2";
}
const char* OPNAME[] = {"Id", "Sz", "Sp", "Sm", "Sx", "Sy"};

CMat local_op(int code, int twoS) {
    const int d = twoS + 1;
    CMat A(size_t(d) * d, 0.0);
    const double S = twoS / 2.0;
    for (int q = 0; q < d; ++q) {
        const double m = q - S;
        const double up = (q + 1 < d) ? std::sqrt(S * (S + 1) - m * (m + 1)) : 0.0;   // <q+1|S+|q>
        const double dn = (q > 0) ? std::sqrt(S * (S + 1) - m * (m - 1)) : 0.0;        // <q-1|S-|q>
        switch (code) {
            case G_ID: A[q * d + q] = 1; break;
            case G_SZ: A[q * d + q] = m; break;
            case G_SP: if (q + 1 < d) A[(q + 1) * d + q] = up; break;
            case G_SM: if (q > 0) A[(q - 1) * d + q] = dn; break;
            case G_SX:
                if (q + 1 < d) A[(q + 1) * d + q] += 0.5 * up;
                if (q > 0) A[(q - 1) * d + q] += 0.5 * dn;
                break;
            case G_SY:
                if (q + 1 < d) A[(q + 1) * d + q] += cplx(0, -0.5) * up;
                if (q > 0) A[(q - 1) * d + q] += cplx(0, 0.5) * dn;
                break;
        }
    }
    return A;
}
CMat matmul(const CMat& A, const CMat& B, int d) {
    CMat C(size_t(d) * d, 0.0);
    for (int i = 0; i < d; ++i)
        for (int k = 0; k < d; ++k) {
            const cplx a = A[i * d + k];
            if (a == cplx(0)) continue;
            for (int j = 0; j < d; ++j) C[i * d + j] += a * B[k * d + j];
        }
    return C;
}
CMat identity(int d) { CMat I(size_t(d) * d, 0.0); for (int i = 0; i < d; ++i) I[i * d + i] = 1; return I; }
// kron for the bond index x = q0 + d0 q1: K[(r0 + d0 r1) D + (c0 + d0 c1)] = A[r0, c0] B[r1, c1]
CMat kron01(const CMat& A, int d0, const CMat& B, int d1) {
    const int D = d0 * d1;
    CMat K(size_t(D) * D, 0.0);
    for (int r0 = 0; r0 < d0; ++r0)
        for (int c0 = 0; c0 < d0; ++c0) {
            const cplx a = A[r0 * d0 + c0];
            if (a == cplx(0)) continue;
            for (int r1 = 0; r1 < d1; ++r1)
                for (int c1 = 0; c1 < d1; ++c1) {
                    const cplx b = B[r1 * d1 + c1];
                    if (b != cplx(0)) K[size_t(r0 + d0 * r1) * D + (c0 + d0 * c1)] += a * b;
                }
        }
    return K;
}

double parse_twoS(const Json& v, const std::string& where) {
    double x = 0;
    if (v.is_num()) x = v.num;
    else if (v.is_str()) {
        const std::string& s = v.str;
        const auto sl = s.find('/');
        if (sl == std::string::npos) x = std::stod(s);
        else x = std::stod(s.substr(0, sl)) / std::stod(s.substr(sl + 1));
    } else throw std::runtime_error(where + ": S is a number or a string such as \"3/2\"");
    const double t = 2 * x;
    const long r = std::lround(t);
    if (std::abs(t - double(r)) > 1e-9 || r < 1 || r > 40)
        throw std::runtime_error(where + ": S = " + fmt(x) + " is not a half-integer between 1/2 and 20");
    return double(r);
}
cplx parse_c(const Json& v, const std::string& where) {
    if (v.is_num()) return v.num;
    if (v.is_arr() && v.size() == 2 && v[0].is_num() && v[1].is_num()) return {v[0].num, v[1].num};
    throw std::runtime_error(where + ": a coefficient is a number or [re, im]");
}

// union-find with parities over sites 0..N-1 and the ground node N
struct ParityUF {
    std::vector<int> par, pty;
    explicit ParityUF(int n) : par(n), pty(n, 0) { for (int i = 0; i < n; ++i) par[i] = i; }
    std::pair<int, int> find(int a) {
        int p = 0, r = a;
        while (par[r] != r) { p ^= pty[r]; r = par[r]; }
        // compress
        int x = a, px = p;
        while (par[x] != x) { const int nx = par[x], npx = px ^ pty[x]; par[x] = r; pty[x] = px; x = nx; px = npx; }
        return {r, p};
    }
    // x_a ^ x_b = r; false on conflict
    bool unite(int a, int b, int r) {
        auto [ra, pa] = find(a);
        auto [rb, pb] = find(b);
        if (ra == rb) return (pa ^ pb) == r;
        par[ra] = rb;
        pty[ra] = pa ^ pb ^ r;
        return true;
    }
};

// symmetric minimal-bounce solution of one linked set (half-shift allocation on a circle)
std::vector<double> half_shift(const std::vector<double>& w) {
    const size_t k = w.size();
    std::vector<double> A(k * k, 0.0), a(k + 1, 0.0);
    for (size_t i = 0; i < k; ++i) a[i + 1] = a[i] + w[i];
    const double S = a[k];
    if (!(S > 0)) return A;
    auto lin = [](double x0, double x1, double y0, double y1) { return std::max(0.0, std::min(x1, y1) - std::max(x0, y0)); };
    for (size_t i = 0; i < k; ++i) {
        double x0 = std::fmod(a[i] + 0.5 * S, S);
        const double x1 = x0 + w[i];
        for (size_t j = 0; j < k; ++j) {
            double ov = lin(x0, std::min(x1, S), a[j], a[j + 1]);
            if (x1 > S) ov += lin(0.0, x1 - S, a[j], a[j + 1]);
            A[i * k + j] = ov;
        }
    }
    // exact symmetry (round-off) and row sums w_i
    for (size_t i = 0; i < k; ++i)
        for (size_t j = i + 1; j < k; ++j) A[i * k + j] = A[j * k + i] = 0.5 * (A[i * k + j] + A[j * k + i]);
    return A;
}

struct Solved { double bounce_weight = 0, max_bounce = 0; };

// weights and exit tables of one vertex type for a given eps (fills t.W, t.Pc if build)
Solved solve_type(GVertexType& t, double eps, bool build) {
    const int D = t.D, L = t.nleg, Q = t.nstate;
    double hmax = -1e300;
    for (int x = 0; x < D; ++x) hmax = std::max(hmax, t.H[size_t(x) * D + x].real());
    t.C = hmax + eps;
    t.eps = eps;
    t.W.assign(Q, 0.0);
    t.Wmax = 0;
    for (int ab = 0; ab < D; ++ab)          // above
        for (int be = 0; be < D; ++be) {    // below
            const double h = t.H[size_t(ab) * D + be].real();
            const double w = (ab == be) ? t.C - h : -h;
            const int s = be + D * ab;
            t.W[s] = w > 0 ? w : 0.0;
            if (ab == be) t.Wmax = std::max(t.Wmax, t.W[s]);
        }
    Solved out;
    if (build) {
        t.Pc.assign(size_t(Q) * L * 2 * 2 * L, 0.0);
        t.Pd.assign(size_t(Q) * L * 2 * (2 * L + 1), 0.0);
        t.Pb.assign(size_t(Q) * (2 * L + 1), 0.0);
        t.odd = false;
        for (int st = 0; st < Q; ++st) {
            if (!(t.W[st] > 0)) continue;
            int dq = 0;
            for (int l = 0; l < t.ns; ++l) dq += t.leg_value(st, t.ns + l) - t.leg_value(st, l);
            if (dq & 1) t.odd = true;
        }
    }
    std::vector<double> w;
    std::vector<int> ys, ds, ts;
    for (int u = 0; u < Q; ++u) {
        w.clear(); ys.clear(); ds.clear(); ts.clear();
        for (int y = 0; y < L; ++y) {
            const int v = t.leg_value(u, y);
            for (int dir = 0; dir < 2; ++dir) {
                const int nv = v + (dir == 0 ? 1 : -1);
                if (nv < 0 || nv >= t.ldim[y]) continue;
                const int tt = u + (nv - v) * t.stride[y];
                if (t.W[tt] > 0) { w.push_back(t.W[tt]); ys.push_back(y); ds.push_back(dir); ts.push_back(tt); }
            }
        }
        const size_t k = w.size();
        const bool hasu = build && t.W[u] > 0;
        if (build && (k || hasu)) {   // open-loop tables: the linked set with u itself as one more element
            std::vector<double> wd = w;
            if (hasu) wd.push_back(t.W[u]);
            const size_t k2 = wd.size();
            const std::vector<double> A2 = half_shift(wd);
            for (size_t i = 0; i < k2; ++i) {
                double row = 0;
                for (size_t j = 0; j < k2; ++j) row += A2[i * k2 + j];
                double* P = (i < k) ? &t.Pd[((size_t(ts[i]) * L + ys[i]) * 2 + (1 - ds[i])) * (2 * L + 1)]
                                    : &t.Pb[size_t(u) * (2 * L + 1)];
                for (size_t j = 0; j < k2; ++j) P[j < k ? ys[j] * 2 + ds[j] : 2 * L] = A2[i * k2 + j] / row;
            }
        }
        if (!k) continue;
        double S = 0, wm = 0;
        for (double x : w) { S += x; wm = std::max(wm, x); }
        out.bounce_weight += std::max(0.0, 2 * wm - S);
        const std::vector<double> A = half_shift(w);
        for (size_t i = 0; i < k; ++i) {
            double row = 0;
            for (size_t j = 0; j < k; ++j) row += A[i * k + j];
            out.max_bounce = std::max(out.max_bounce, A[i * k + i] / w[i]);
            if (!build) continue;
            // element i is the state t_i entered at leg y_i with the opposite change (t_i - delta_i @ y_i = u)
            const int edir = 1 - ds[i];
            double* P = &t.Pc[((size_t(ts[i]) * L + ys[i]) * 2 + edir) * 2 * L];
            for (size_t j = 0; j < k; ++j) P[ys[j] * 2 + ds[j]] = A[i * k + j] / row;
        }
    }
    if (build) {   // cumulative, the last non-zero exit forced to 1
        auto cum = [](std::vector<double>& P, int w) {
            for (size_t base = 0; base < P.size(); base += w) {
                double c = 0;
                int last = -1;
                for (int x = 0; x < w; ++x) { if (P[base + x] > 0) last = x; c += P[base + x]; P[base + x] = c; }
                if (last >= 0) for (int x = last; x < w; ++x) P[base + x] = 1.0;
            }
        };
        cum(t.Pc, 2 * L);
        cum(t.Pd, 2 * L + 1);
        cum(t.Pb, 2 * L + 1);
    }
    return out;
}

}  // namespace

// ---------------------------------------------------------------------------------------------------------------------
std::string GModel::term_text(size_t k) const {
    const GTerm& t = terms[k];
    std::string s = fmtc(t.c);
    for (auto& [o, i] : t.ops) s += std::string(" ") + OPNAME[o] + "_" + std::to_string(i);
    if (t.hc) s += " + h.c.";
    return s;
}

GModel read_spin_model(const std::string& text) {
    const Json doc = Json::parse(text);
    if (!doc.is_obj()) throw std::runtime_error("model file: a spin_model document is a JSON object");
    if (!doc.has("format") || !doc.at("format").is_str() || doc.at("format").str != "spin_model/1")
        throw std::runtime_error("model file: not a spin_model/1 document (\"format\": \"spin_model/1\")");
    const std::string expand_hint = "expand the file to the explicit form with spin_model first: "
                                    "python -m qmc_suite.spinmodel explicit <file> > <explicit.json>";
    if (doc.has("lattice")) throw GsseRefusal("lattice form: " + expand_hint);
    static const std::set<std::string> keys = {"format", "name", "energy_unit", "description", "meta", "N", "S", "bc",
                                               "frames", "terms", "constant", "geometry"};
    for (auto& [k, v] : doc.obj)
        if (!keys.count(k)) throw std::runtime_error("model file: unknown key '" + k + "' in the explicit form");
    GModel m;
    if (doc.has("bc")) {
        const std::string bc = doc.at("bc").string("bc");
        if (bc == "infinite") throw GsseRefusal("\"bc\": \"infinite\": an infinite chain of cells is for DMRG; QMC needs a finite cluster");
        if (bc != "finite") throw std::runtime_error("model file: bc is 'finite' or 'infinite'");
    }
    const double Nd = doc.at("N").number("N");
    if (Nd < 1 || Nd != std::floor(Nd)) throw std::runtime_error("model file: N must be a positive integer");
    m.N = int(Nd);
    const Json S = doc.has("S") ? doc.at("S") : Json();
    if (S.is_arr()) {
        if ((int)S.size() != m.N) throw std::runtime_error("model file: S has " + std::to_string(S.size()) + " entries for N = " + std::to_string(m.N));
        for (size_t k = 0; k < S.size(); ++k) m.twoS.push_back(int(parse_twoS(S[k], "S[" + std::to_string(k) + "]")));
    } else {
        const int t = S.is_null() ? 1 : int(parse_twoS(S, "S"));
        m.twoS.assign(m.N, t);
    }
    if (doc.has("name") && doc.at("name").is_str()) m.name = doc.at("name").str;
    if (doc.has("energy_unit") && doc.at("energy_unit").is_str()) m.energy_unit = doc.at("energy_unit").str;
    if (doc.has("meta") && doc.at("meta").is_obj() && doc.at("meta").has("spin_model_hash") &&
        doc.at("meta").at("spin_model_hash").is_str())
        m.spin_model_hash = doc.at("meta").at("spin_model_hash").str;
    if (doc.has("constant")) m.constant = parse_c(doc.at("constant"), "constant");
    std::vector<std::string> shortcuts;
    if (doc.has("terms")) {
        const Json& T = doc.at("terms");
        if (!T.is_arr()) throw std::runtime_error("model file: 'terms' is a list");
        for (size_t k = 0; k < T.size(); ++k) {
            const Json& t = T[k];
            const std::string where = "terms[" + std::to_string(k) + "]";
            if (!t.is_obj()) throw std::runtime_error("model file: " + where + " is not an object");
            bool sc = false;
            for (auto& [key, v] : t.obj) {
                if (key == "exchange" || key == "field" || key == "single_ion" || key == "chirality" || key == "sites") sc = true;
                else if (key == "on") throw GsseRefusal(where + ": 'on' belongs to the lattice form; " + expand_hint);
                else if (key != "c" && key != "ops" && key != "hc" && key != "frame")
                    throw std::runtime_error("model file: " + where + ": unknown key '" + key + "'");
            }
            if (sc) { shortcuts.push_back(where); continue; }
            GTerm g;
            g.c = t.has("c") ? parse_c(t.at("c"), where) : cplx(1.0);
            if (t.has("hc")) {
                if (t.at("hc").kind != Json::Bool) throw std::runtime_error("model file: " + where + ": hc is true or false");
                g.hc = t.at("hc").b;
            }
            if (t.has("frame") && !(t.at("frame").is_str() && t.at("frame").str == "local"))
                throw std::runtime_error("model file: " + where + ": product terms act in the sites' own frames ('frame': 'local')");
            if (!t.has("ops") || !t.at("ops").is_arr() || t.at("ops").size() == 0)
                throw std::runtime_error("model file: " + where + ": 'ops' is a non-empty list of [op, site]");
            for (auto& f : t.at("ops").arr) {
                if (!f.is_arr() || f.size() != 2 || !f[0].is_str() || !f[1].is_num())
                    throw std::runtime_error("model file: " + where + ": a factor is [op, site]");
                int code = -1;
                for (int c = 0; c < 6; ++c) if (f[0].str == OPNAME[c]) code = c;
                if (code < 0) throw std::runtime_error("model file: " + where + ": unknown operator '" + f[0].str + "' (Sx Sy Sz Sp Sm Id)");
                const double s = f[1].num;
                if (s < 0 || s >= m.N || s != std::floor(s)) throw std::runtime_error("model file: " + where + ": site " + fmt(s) + " out of range");
                g.ops.push_back({code, int(s)});
            }
            m.terms.push_back(std::move(g));
        }
    }
    if (!shortcuts.empty()) {
        std::string w;
        for (size_t k = 0; k < shortcuts.size() && k < 5; ++k) w += (k ? ", " : "") + shortcuts[k];
        if (shortcuts.size() > 5) w += ", ...";
        throw GsseRefusal("shortcut terms (exchange, field, single_ion, chirality) in " + w + ": " + expand_hint);
    }
    return m;
}

// ---------------------------------------------------------------------------------------------------------------------
GsseTables::GsseTables(const GModel& m, double eps, const std::string& pat) {
    N = m.N;
    twoS = m.twoS;
    eps_arg = eps;
    model_name = m.name;
    spin_model_hash = m.spin_model_hash;
    for (int t : twoS) max_twoS = std::max(max_twoS, t);
    std::vector<std::string> refuse;
    constant = 0;
    cplx cst = m.constant;
    // 1. terms -> pair and site matrices
    std::map<std::pair<int, int>, CMat> pairs;
    std::map<int, CMat> sitesM;
    std::vector<size_t> multi;
    for (size_t k = 0; k < m.terms.size(); ++k) {
        const GTerm& t = m.terms[k];
        std::vector<int> st;
        for (auto& [o, s] : t.ops) if (o != G_ID && std::find(st.begin(), st.end(), s) == st.end()) st.push_back(s);
        std::sort(st.begin(), st.end());
        if (st.size() > 2) { multi.push_back(k); continue; }
        auto prod_on = [&](int s) {
            const int d = twoS[s] + 1;
            CMat A = identity(d);
            for (auto& [o, ss] : t.ops) if (ss == s && o != G_ID) A = matmul(A, local_op(o, twoS[s]), d);
            return A;
        };
        auto add_hc = [&](CMat& acc, const CMat& M, int D) {
            for (int i = 0; i < D; ++i)
                for (int j = 0; j < D; ++j) {
                    acc[size_t(i) * D + j] += t.c * M[size_t(i) * D + j];
                    if (t.hc) acc[size_t(i) * D + j] += std::conj(t.c * M[size_t(j) * D + i]);
                }
        };
        if (st.empty()) { cst += t.c; if (t.hc) cst += std::conj(t.c); continue; }
        if (st.size() == 1) {
            const int d = twoS[st[0]] + 1;
            CMat& acc = sitesM[st[0]];
            if (acc.empty()) acc.assign(size_t(d) * d, 0.0);
            add_hc(acc, prod_on(st[0]), d);
        } else {
            const int d0 = twoS[st[0]] + 1, d1 = twoS[st[1]] + 1, D = d0 * d1;
            CMat& acc = pairs[{st[0], st[1]}];
            if (acc.empty()) acc.assign(size_t(D) * D, 0.0);
            add_hc(acc, kron01(prod_on(st[0]), d0, prod_on(st[1]), d1), D);
        }
    }
    if (!multi.empty()) {
        std::string r = std::to_string(multi.size()) + " term(s) act on three or more sites, which the general SSE does not treat "
                        "(its vertices act on one or two sites); for spin-1/2 models the suite's GFMC takes loop terms "
                        "(exact when sign-free, fixed node otherwise). First:";
        for (size_t k = 0; k < multi.size() && k < 5; ++k) r += (k ? "; " : " ") + m.term_text(multi[k]);
        refuse.push_back(r);
    }
    if (std::abs(cst.imag()) > 1e-12 * std::max(1.0, std::abs(cst.real())))
        refuse.push_back("the constant has an imaginary part " + fmt(cst.imag()) + ": H is not Hermitian");
    constant = cst.real();
    // 2. site matrices into bonds
    nbonds_site.assign(N, 0);
    for (auto& [ij, M] : pairs) { ++nbonds_site[ij.first]; ++nbonds_site[ij.second]; }
    struct Group { int ns; std::array<int, 2> s; CMat H; };
    std::vector<Group> groups;
    for (auto& [ij, M] : pairs) groups.push_back({2, {ij.first, ij.second}, M});
    for (auto& [s, M] : sitesM) {
        const int d = twoS[s] + 1;
        if (nbonds_site[s] == 0) { groups.push_back({1, {s, -1}, M}); continue; }
        const double f = 1.0 / nbonds_site[s];
        for (auto& g : groups) {
            if (g.ns != 2 || (g.s[0] != s && g.s[1] != s)) continue;
            const int d0 = twoS[g.s[0]] + 1, d1 = twoS[g.s[1]] + 1;
            CMat Ms(M.size());
            for (size_t x = 0; x < M.size(); ++x) Ms[x] = f * M[x];
            const CMat K = g.s[0] == s ? kron01(Ms, d, identity(d1), d1) : kron01(identity(d0), d0, Ms, d);
            for (size_t x = 0; x < K.size(); ++x) g.H[x] += K[x];
        }
    }
    // 3. scale, Hermiticity, trivial groups
    double scale = 0;
    for (auto& g : groups) for (auto& x : g.H) scale = std::max(scale, std::abs(x));
    const double tol = 1e-12 * std::max(scale, 1e-300), htol = 1e-10 * std::max(scale, 1e-300);
    auto gname = [&](const Group& g) {
        return g.ns == 2 ? "sites (" + std::to_string(g.s[0]) + "," + std::to_string(g.s[1]) + ")" : "site " + std::to_string(g.s[0]);
    };
    auto dimsof = [&](const Group& g) {
        std::array<int, 2> d{twoS[g.s[0]] + 1, g.ns == 2 ? twoS[g.s[1]] + 1 : 1};
        return d;
    };
    auto levels = [&](const Group& g, int x) {   // local index -> levels
        const auto d = dimsof(g);
        return std::array<int, 2>{x % d[0], g.ns == 2 ? x / d[0] : 0};
    };
    auto trans_text = [&](const Group& g, int ab, int be) {
        const auto la = levels(g, ab), lb = levels(g, be);
        std::string s;
        for (int k = 0; k < g.ns; ++k)
            s += (k ? ", " : "") + std::string("m") + std::to_string(g.s[k]) + " " + mstr(lb[k], twoS[g.s[k]]) + "->" + mstr(la[k], twoS[g.s[k]]);
        return s;
    };
    {
        std::vector<Group> kept;
        int nherm = 0;
        std::string first_herm;
        for (auto& g : groups) {
            const int D = (int)std::lround(std::sqrt(double(g.H.size())));
            double bad = 0;
            for (int i = 0; i < D; ++i)
                for (int j = 0; j < D; ++j) bad = std::max(bad, std::abs(g.H[size_t(i) * D + j] - std::conj(g.H[size_t(j) * D + i])));
            if (bad > htol) { if (!nherm++) first_herm = gname(g); continue; }
            // a multiple of the identity carries no dynamics: its value joins the constant
            bool ident = true;
            const cplx d0 = g.H[0];
            for (int i = 0; i < D && ident; ++i)
                for (int j = 0; j < D && ident; ++j) ident = std::abs(g.H[size_t(i) * D + j] - (i == j ? d0 : cplx(0))) <= tol;
            if (ident) { constant += d0.real(); continue; }
            kept.push_back(std::move(g));
        }
        if (nherm)
            refuse.push_back(std::to_string(nherm) + " bond(s) are not Hermitian on their own (first: " + first_herm +
                             "); write each term with its Hermitian conjugate on the same sites");
        groups.swap(kept);
    }
    // 4. sign certificate: parity equations per off-diagonal element
    ParityUF uf(N + 1);
    struct Edge { int a, b, r; std::string what; };
    std::vector<std::vector<std::pair<int, int>>> adj(N + 1);   // accepted equations: (neighbour, edge index)
    std::vector<Edge> edges;
    std::vector<std::string> sign_bad;
    int nconf = 0;
    std::string first_cycle;
    u1 = true;
    for (auto& g : groups) {
        const auto d = dimsof(g);
        const int D = d[0] * d[1];
        std::map<std::array<int, 2>, std::pair<int, std::string>> cls;   // parity class -> (required r, first element)
        std::set<std::array<int, 2>> both;
        for (int ab = 0; ab < D; ++ab)
            for (int be = 0; be < D; ++be) {
                if (ab == be) continue;
                const cplx v = g.H[size_t(ab) * D + be];
                if (std::abs(v) <= tol) continue;
                const auto la = levels(g, ab), lb = levels(g, be);
                int dq = 0;
                for (int k = 0; k < g.ns; ++k) dq += la[k] - lb[k];
                if (dq != 0) u1 = false;
                const std::string el = gname(g) + ": <" + trans_text(g, ab, be) + "> = " + fmtc(v);
                if (std::abs(v.imag()) > tol) { sign_bad.push_back("complex element " + el); continue; }
                const std::array<int, 2> p{(la[0] - lb[0]) & 1, g.ns == 2 ? (la[1] - lb[1]) & 1 : 0};
                const int r = v.real() > 0 ? 1 : 0;
                auto it = cls.find(p);
                if (it == cls.end()) cls[p] = {r, el};
                else if (it->second.first != r && !both.count(p)) {
                    both.insert(p);
                    sign_bad.push_back("elements of both signs that no rotation separates (they depend on the other spin "
                                       "or on the levels): " + it->second.second + " and " + el);
                }
            }
        for (auto& [p, re] : cls) {
            if (both.count(p)) continue;
            const int r = re.first;
            int a = -1, b = -1;
            if (p[0] && p[1]) { a = g.s[0]; b = g.s[1]; }
            else if (p[0]) { a = g.s[0]; b = N; }
            else if (p[1]) { a = g.s[1]; b = N; }
            else {
                if (r) sign_bad.push_back("positive element that no pi rotation changes (even level changes): " + re.second);
                continue;
            }
            if (uf.unite(a, b, r)) {
                adj[a].push_back({b, (int)edges.size()});
                adj[b].push_back({a, (int)edges.size()});
                edges.push_back({a, b, r, re.second});
            } else if (++nconf == 1) {
                // the frustrated cycle: path a -> b among accepted equations, plus this one
                std::vector<int> prev(N + 1, -2), pedge(N + 1, -1);
                std::deque<int> dq{a};
                prev[a] = -1;
                while (!dq.empty() && prev[b] == -2) {
                    const int x = dq.front(); dq.pop_front();
                    for (auto [y, e] : adj[x]) if (prev[y] == -2) { prev[y] = x; pedge[y] = e; dq.push_back(y); }
                }
                std::vector<std::string> cyc{re.second};
                std::string sites = (a < N ? std::to_string(a) : "ground");
                for (int x = b; x != a && x >= 0 && prev[x] != -2; x = prev[x]) {
                    if (pedge[x] >= 0) cyc.push_back(edges[pedge[x]].what);
                    sites += " " + (x < N ? std::to_string(x) : "ground");
                }
                first_cycle = "frustrated: no pi rotation about local z makes all of these <= 0 at once (a cycle through sites " +
                              sites + "):";
                for (size_t k = 0; k < cyc.size() && k < 8; ++k) first_cycle += "\n    " + cyc[k];
                if (cyc.size() > 8) first_cycle += "\n    ...";
            }
        }
    }
    if (!sign_bad.empty()) {
        std::string r = "sign problem: " + std::to_string(sign_bad.size()) + " element(s) that no gauge makes <= 0:";
        for (size_t k = 0; k < sign_bad.size() && k < 8; ++k) r += "\n    " + sign_bad[k];
        if (sign_bad.size() > 8) r += "\n    ...";
        refuse.push_back(r);
    }
    if (nconf) refuse.push_back("sign problem, " + first_cycle + "\n  (" + std::to_string(nconf) + " conflicting equation(s) in all)");
    // vertex table size
    for (auto& g : groups) {
        const auto d = dimsof(g);
        const double Q = std::pow(double(d[0] * d[1]), 2);
        if (Q * 2 * g.ns * 2 * 4 * g.ns > 5e7) {
            refuse.push_back(gname(g) + ": the vertex table (" + fmt(Q) + " states) is too large for this engine");
            break;
        }
    }
    if (!refuse.empty()) {
        std::string msg = "qmc-gsse cannot run this model";
        if (!m.name.empty()) msg += " (" + m.name + ")";
        msg += ":";
        for (auto& r : refuse) msg += "\n  - " + r;
        throw GsseRefusal(msg);
    }
    // 5. the gauge and the gauged matrices
    gauge.assign(N, 0);
    {
        const auto [rg, pg] = uf.find(N);
        for (int s = 0; s < N; ++s) {
            const auto [r, p] = uf.find(s);
            gauge[s] = (r == rg) ? (p ^ pg) : p;
        }
    }
    int nrot = 0;
    for (int g : gauge) nrot += g;
    gauge_text = nrot ? "pi rotation about the local z axis on " + std::to_string(nrot) + " of " + std::to_string(N) + " sites"
                      : "identity (the file's own frames)";
    for (auto& g : groups) {
        const auto d = dimsof(g);
        const int D = d[0] * d[1];
        for (int ab = 0; ab < D; ++ab)
            for (int be = 0; be < D; ++be) {
                if (ab == be) continue;
                const auto la = levels(g, ab), lb = levels(g, be);
                int par = 0;
                for (int k = 0; k < g.ns; ++k) par ^= gauge[g.s[k]] & ((la[k] - lb[k]) & 1);
                cplx& v = g.H[size_t(ab) * D + be];
                if (std::abs(v) <= tol) { v = 0; continue; }
                v = cplx(par ? -v.real() : v.real(), 0.0);
                if (v.real() > tol) throw std::logic_error("gauge solution failed on " + gname(g));
                if (v.real() > 0) v = 0;
            }
        for (int x = 0; x < D; ++x) g.H[size_t(x) * D + x] = cplx(g.H[size_t(x) * D + x].real(), 0.0);
    }
    // 6. vertex types (bonds with bit-identical gauged matrices share one)
    std::map<std::vector<double>, int> tindex;
    for (auto& g : groups) {
        const auto d = dimsof(g);
        std::vector<double> key{double(g.ns), double(d[0]), double(d[1])};
        for (auto& x : g.H) key.push_back(x.real());
        auto it = tindex.find(key);
        int ty;
        if (it == tindex.end()) {
            ty = (int)types.size();
            tindex[key] = ty;
            GVertexType t;
            t.ns = g.ns; t.nleg = 2 * g.ns; t.d = d; t.D = d[0] * d[1]; t.nstate = t.D * t.D;
            for (int l = 0; l < t.nleg; ++l) t.ldim[l] = d[l % g.ns];
            int st = 1;
            for (int l = 0; l < t.nleg; ++l) { t.stride[l] = st; st *= t.ldim[l]; }
            t.H = g.H;
            types.push_back(std::move(t));
        } else ty = it->second;
        GBond b;
        b.ns = g.ns; b.s = g.s; b.type = ty;
        bonds.push_back(b);
        ++types[ty].nbonds;
    }
    // 7. eps and exit tables per type
    static const double F[] = {0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.6, 0.75, 1.0, 1.25, 1.5, 2.0, 3.0, 4.0};
    for (auto& t : types) {
        double lo = 1e300, hi = -1e300, off = 0;
        for (int a = 0; a < t.D; ++a)
            for (int b = 0; b < t.D; ++b) {
                const double v = t.H[size_t(a) * t.D + b].real();
                if (a == b) { lo = std::min(lo, v); hi = std::max(hi, v); }
                else off = std::max(off, std::abs(v));
            }
        t.scale = (hi - lo) + off;
        double e = eps;
        if (eps < 0) {
            int best = 0;
            double bw = 1e300;
            std::vector<Solved> sol;
            for (int k = 0; k < 15; ++k) {
                sol.push_back(solve_type(t, F[k] * t.scale, false));
                if (sol[k].bounce_weight < bw * (1 - 1e-12)) { bw = sol[k].bounce_weight; best = k; }
            }
            while (best < 14 && sol[best].max_bounce > 0.25) ++best;
            e = F[best] * t.scale;
        }
        const Solved s = solve_type(t, e, true);
        t.bounce_weight = s.bounce_weight;
        t.max_bounce = s.max_bounce;
    }
    // 8. shift, alias, op codes
    for (auto& t : types) has_odd = has_odd || t.odd;
    shift = constant;
    std::vector<double> aw;
    for (size_t b = 0; b < bonds.size(); ++b) {
        const GVertexType& t = types[bonds[b].type];
        shift += t.C;
        Amax = std::max<int64_t>(Amax, t.D);
        if (t.Wmax > 0) { aw.push_back(t.Wmax); alias_bond.push_back((int32_t)b); Lambda += t.Wmax; }
    }
    alias.build(aw);
    if (pat == "gauge") {
        if (nrot) { pattern.resize(N); for (int s = 0; s < N; ++s) pattern[s] = gauge[s] ? -1.0 : 1.0; }
    } else if (pat != "none") throw std::invalid_argument("pattern: gauge | none (explicit weights through set_pattern)");
}

void GsseTables::set_pattern(const std::vector<double>& w) {
    if (!w.empty() && (int)w.size() != N) throw std::invalid_argument("pattern: one weight per site");
    pattern = w;
}

void GsseTables::set_sectors(const std::vector<double>& m) {
    if (!m.empty() && !u1) throw std::invalid_argument("sectors: the model does not conserve total S^z, so its sectors are not defined");
    for (double x : m)
        if (std::abs(2 * x - std::round(2 * x)) > 1e-9) throw std::invalid_argument("sectors: total S^z values are half-integers");
    sectors = m;
}

std::string GsseTables::sector_name(double m) {
    char b[32];
    if (std::abs(m - std::round(m)) < 1e-9) std::snprintf(b, sizeof b, "%d", int(std::lround(m)));
    else std::snprintf(b, sizeof b, "%g", m);
    return b;
}

std::vector<std::string> GsseTables::obs_names() const {
    std::vector<std::string> v = {"n", "n2", "E", "M", "M2", "Xz"};
    if (!pattern.empty()) { v.push_back("Ms"); v.push_back("Ms2"); v.push_back("Xs"); }
    for (double m : sectors) { v.push_back("w" + sector_name(m)); v.push_back("nw" + sector_name(m)); }
    return v;
}

std::string GsseTables::summary() const {
    std::ostringstream o;
    int n1 = 0;
    for (auto& b : bonds) n1 += b.ns == 1;
    o << "general SSE: N=" << N << " bonds=" << bonds.size() - n1 << " site-vertices=" << n1 << " types=" << types.size()
      << " 2S=" << max_twoS << (u1 ? " U(1)" : " no-U(1)") << (has_odd ? " open-loops" : "") << " gauge: " << gauge_text << " shift=" << fmt(shift)
      << " constant=" << fmt(constant) << " eps=" << (eps_arg < 0 ? "auto" : fmt(eps_arg));
    return o.str();
}

std::string GsseTables::vertex_report() const {
    std::ostringstream o;
    for (size_t k = 0; k < types.size(); ++k) {
        const auto& t = types[k];
        o << "type " << k << ": ns=" << t.ns << " d=" << t.d[0] << (t.ns == 2 ? "x" + std::to_string(t.d[1]) : "") << " bonds=" << t.nbonds
          << " scale=" << fmt(t.scale) << " eps=" << fmt(t.eps) << " C=" << fmt(t.C) << " Wmax=" << fmt(t.Wmax)
          << " bounce_weight=" << fmt(t.bounce_weight) << " max_bounce=" << fmt(t.max_bounce) << "\n  weights (state below->above: W):";
        int c = 0;
        for (int s = 0; s < t.nstate; ++s)
            if (t.W[s] > 0) {
                if (c++ % 6 == 0) o << "\n   ";
                o << " " << s % t.D << "->" << s / t.D << ":" << fmt(t.W[s]);
            }
        o << "\n";
    }
    return o.str();
}

std::string GsseTables::canonical() const {
    std::ostringstream o;
    char b[40];
    o << "qmc-gsse-model-v1 N=" << N << " twoS=";
    for (int t : twoS) o << t << ",";
    std::snprintf(b, sizeof b, " const=%.17g", constant);
    o << b << " gauge=";
    for (int g : gauge) o << g;
    for (auto& bd : bonds) o << "\nb " << bd.s[0] << " " << bd.s[1] << " " << bd.type;
    for (auto& t : types) {
        o << "\nt " << t.ns << " " << t.d[0] << " " << t.d[1];
        for (auto& x : t.H) { std::snprintf(b, sizeof b, " %.17g", x.real()); o << b; }
    }
    return o.str();
}

std::string GsseTables::hash() const {
    uint64_t h = 1469598103934665603ULL;
    for (unsigned char c : canonical()) { h ^= c; h *= 1099511628211ULL; }
    char b[17];
    std::snprintf(b, sizeof b, "%016llx", (unsigned long long)h);
    return b;
}

// ---------------------------------------------------------------------------------------------------------------------
SseGeneral::SseGeneral(const GsseTables& t, double b) : T(&t), beta(b) {
    q.assign(t.N, 0);
    first_.assign(t.N, -1);
    last_.assign(t.N, -1);
}

void SseGeneral::randomize(Rng& r, int64_t cutoff) {
    for (int i = 0; i < T->N; ++i) q[i] = (uint8_t)r.below(T->twoS[i] + 1);
    ops.assign(std::max<int64_t>(cutoff, 4), 0);
    n = 0;
}

int SseGeneral::bond_index_below(int b) const {
    const GBond& bd = T->bonds[b];
    const GVertexType& t = T->types[bd.type];
    return bd.ns == 2 ? cur_[bd.s[0]] + t.d[0] * cur_[bd.s[1]] : cur_[bd.s[0]];
}

void SseGeneral::diagonal(Rng& r) {
    const GsseTables& t = *T;
    cur_ = q;
    const int64_t M = (int64_t)ops.size();
    const double bL = beta * t.Lambda;
    vb_.clear(); vs_.clear(); vt_.clear(); vpos_.clear();
    std::fill(first_.begin(), first_.end(), -1);
    std::fill(last_.begin(), last_.end(), -1);
    link_.resize(4 * (size_t)std::max<int64_t>(n, 1) + 64);
    auto vertex = [&](int64_t p, int b, int below, int above) {
        const GBond& bd = t.bonds[b];
        const GVertexType& ty = t.types[bd.type];
        const int64_t v = (int64_t)vb_.size();
        vb_.push_back(b);
        vs_.push_back(below + ty.D * above);
        vt_.push_back(bd.type);
        vpos_.push_back(p);
        if ((size_t)(4 * v + 4) > link_.size()) link_.resize(2 * link_.size() + 64);
        for (int k = 0; k < bd.ns; ++k) {
            const int s = bd.s[k];
            const int64_t lb = 4 * v + k, la = 4 * v + bd.ns + k;
            if (last_[s] >= 0) { link_[last_[s]] = lb; link_[lb] = last_[s]; }
            else first_[s] = lb;
            last_[s] = la;
        }
        if (above != below) {
            for (int k = 0; k < bd.ns; ++k) cur_[bd.s[k]] = (uint8_t)(k == 0 ? above % ty.d[0] : above / ty.d[0]);
        }
    };
    for (int64_t p = 0; p < M; ++p) {
        const int64_t op = ops[p];
        if (op == 0) {
            if (!(bL > 0)) continue;
            const double x = bL / double(M - n);
            if (x < 1 && r.uniform() >= x) continue;
            const int b = t.alias_bond[t.alias.draw(r)];
            const GVertexType& ty = t.types[t.bonds[b].type];
            const int be = bond_index_below(b);
            const double w = ty.W[be + ty.D * be];
            if (w >= ty.Wmax || r.uniform() * ty.Wmax < w) {
                ops[p] = 1 + int64_t(b) * t.Amax + be;
                ++n;
                vertex(p, b, be, be);
            }
        } else {
            const int b = int((op - 1) / t.Amax);
            const int ab = int((op - 1) % t.Amax);
            const int be = bond_index_below(b);
            if (ab != be) { vertex(p, b, be, ab); continue; }
            const double x = double(M - n + 1) / bL;
            if (x >= 1 || r.uniform() < x) { ops[p] = 0; --n; }
            else vertex(p, b, be, ab);
        }
    }
}

void SseGeneral::close_links() {
    for (int s = 0; s < T->N; ++s)
        if (first_[s] >= 0) { link_[first_[s]] = last_[s]; link_[last_[s]] = first_[s]; }
}

void SseGeneral::loop_update(Rng& r) {
    const GsseTables& t = *T;
    const int64_t nv = n;
    if (nv == 0) return;
    const uint64_t cap = uint64_t(loop_cap * double(4 * nv + 100));
    // The nloops adaptation sees the attempts made before a loop undone by the hang guard and their visits (`tried`,
    // `kept`, and `kept_c` with each loop counted at most 2n), not the undone loop: it changed nothing, and its length
    // is unknown (> cap). Counting its cap visits dropped nloops to 1 for thousands of sweeps after one runaway loop
    // while the string was still filling, and a configuration that one loop per sweep cannot equilibrate kept making
    // runaway loops (docs/sse_general.md, "Limits"). Long loops that do close are bounded by long_ratio (LoopAdapt).
    uint64_t steps_phase = 0, kept = 0, kept_c = 0;
    const uint64_t two_n = uint64_t(2 * nv);
    int64_t tried = nloops;
    // Undo record of a loop for the hang guard, (vertex, state before the visit): one entry per visit until it holds
    // n + 64 entries; then it keeps only each vertex's first entry (its state before the loop) and records only vertices
    // not yet recorded in this loop, so it never holds more than n + 64 entries however long the loop runs. Restoring the
    // entries in reverse order gives the configuration before the loop either way (each vertex's first entry is applied
    // last), and the random path does not depend on the record, so the output at a fixed seed is unchanged. One entry
    // per visit held 16 bytes x up to loop_cap (4n + 100) visits: ~3.5 GB for one runaway loop at n ~ 5900.
    const size_t undo_limit = size_t(nv) + 64;
    bool once = false;
    auto record = [&](int64_t v, int32_t s) {
        if (!once) {
            undo_.push_back({v, s});
            if (undo_.size() < undo_limit) return;
            if (undo_mark_.size() < vs_.size()) undo_mark_.resize(vs_.size(), 0);
            ++undo_epoch_;
            size_t w = 0;
            for (const auto& u : undo_)
                if (undo_mark_[u.first] != undo_epoch_) { undo_mark_[u.first] = undo_epoch_; undo_[w++] = u; }
            undo_.resize(w);
            once = true;
        } else if (undo_mark_[v] != undo_epoch_) {
            undo_mark_[v] = undo_epoch_;
            undo_.push_back({v, s});
        }
    };
    for (int64_t k = 0; k < nloops; ++k) {
        const bool open = t.has_odd && r.below(2) == 1;
        int64_t j;
        int e;
        if (open) {
            // birth at a uniformly chosen vertex: s -> s + delta_x @ x, or nothing (the null element of its linked set)
            const int64_t v = (int64_t)r.below((uint64_t)nv);
            const GVertexType& ty = t.types[vt_[v]];
            const int s = vs_[v], W2 = 2 * ty.nleg + 1;
            const double* P = &ty.Pb[size_t(s) * W2];
            const double uu = r.uniform();
            int x2 = 0;
            while (x2 < W2 - 1 && uu >= P[x2]) ++x2;
            if (x2 == W2 - 1) { ++nostart; continue; }
            const int x = x2 >> 1, dx = x2 & 1;
            undo_.clear();
            once = false;
            record(v, s);
            vs_[v] = s + (dx == 0 ? 1 : -1) * ty.stride[x];
            j = link_[4 * v + x];
            e = dx;
        } else {
            int64_t v;
            int l;
            do { v = (int64_t)r.below((uint64_t)nv); l = (int)r.below(4); } while (l >= t.types[vt_[v]].nleg);
            const int dir0 = (int)r.below(2);
            const GVertexType& ty = t.types[vt_[v]];
            const int val = ty.leg_value(vs_[v], l) + (dir0 == 0 ? 1 : -1);
            if (val < 0 || val >= ty.ldim[l]) { ++nostart; continue; }
            undo_.clear();
            once = false;
            j = 4 * v + l;
            e = dir0;
        }
        ++loops;
        uint64_t steps = 0;
        bool aborted = false;
        while (true) {
            const int64_t vv = j >> 2;
            const int ll = int(j & 3);
            const GVertexType& ty = t.types[vt_[vv]];
            const int s = vs_[vv];
            const int W2 = open ? 2 * ty.nleg + 1 : 2 * ty.nleg;
            const double* P = open ? &ty.Pd[((size_t(s) * ty.nleg + ll) * 2 + e) * W2]
                                   : &ty.Pc[((size_t(s) * ty.nleg + ll) * 2 + e) * W2];
            const double u = r.uniform();
            int x2 = 0;
            while (x2 < W2 - 1 && u >= P[x2]) ++x2;
            record(vv, s);
            ++steps;
            if (open && x2 == 2 * ty.nleg) {          // death: only the entrance leg changes
                vs_[vv] = s + (e == 0 ? 1 : -1) * ty.stride[ll];
                break;
            }
            const int x = x2 >> 1, dx = x2 & 1;
            const int s2 = s + (e == 0 ? 1 : -1) * ty.stride[ll] + (dx == 0 ? 1 : -1) * ty.stride[x];
            vs_[vv] = s2;
            if (x == ll && dx != e) ++bounces;
            const int64_t jx = 4 * vv + x, jn = link_[jx];
            if (!open) {
                const int64_t vn = jn >> 2;
                const int vxv = ty.leg_value(s2, x), vnv = t.types[vt_[vn]].leg_value(vs_[vn], int(jn & 3));
                if (vxv == vnv) break;                 // the defect of the start link is gone: closed
            }
            j = jn;
            e = dx;
            if (steps_phase + steps > cap) { aborted = true; break; }
        }
        steps_phase += steps;
        loop_steps += steps;
        if (aborted) {
            for (auto it = undo_.rbegin(); it != undo_.rend(); ++it) vs_[it->first] = it->second;
            ++aborts;
            tried = k;
            break;
        }
        kept = steps_phase;
        kept_c += std::min(steps, two_n);
    }
    if (adapt) nloops = adapt_state.update(nloops, kept, kept_c, tried, n, long_ratio);
}

void SseGeneral::write_back(Rng& r) {
    const GsseTables& t = *T;
    const int N = t.N;
    for (int s = 0; s < N; ++s) {
        if (first_[s] >= 0) {
            const int64_t lb = first_[s];
            q[s] = (uint8_t)t.types[vt_[lb >> 2]].leg_value(vs_[lb >> 2], int(lb & 3));
        } else q[s] = (uint8_t)r.below(t.twoS[s] + 1);
    }
    for (size_t v = 0; v < vb_.size(); ++v) {
        const GVertexType& ty = t.types[vt_[v]];
        ops[vpos_[v]] = 1 + int64_t(vb_[v]) * t.Amax + vs_[v] / ty.D;
    }
    // M_p and M_s,p after each operator (periodic: the state after the last is the state at tau = 0)
    double M = 0, Ms = 0;
    const bool pat = !t.pattern.empty();
    for (int s = 0; s < N; ++s) {
        const double m = q[s] - 0.5 * t.twoS[s];
        M += m;
        if (pat) Ms += t.pattern[s] * m;
    }
    M0_ = M; Ms0_ = Ms;
    sM_ = sM2_ = sMs_ = sMs2_ = 0;
    for (size_t v = 0; v < vb_.size(); ++v) {
        const GVertexType& ty = t.types[vt_[v]];
        const GBond& bd = t.bonds[vb_[v]];
        const int s = vs_[v];
        for (int k = 0; k < bd.ns; ++k) {
            const int dq = ty.leg_value(s, bd.ns + k) - ty.leg_value(s, k);
            if (dq) { M += dq; if (pat) Ms += t.pattern[bd.s[k]] * dq; }
        }
        sM_ += M; sM2_ += M * M;
        if (pat) { sMs_ += Ms; sMs2_ += Ms * Ms; }
    }
}

void SseGeneral::sweep(Rng& r, bool allow_grow) {
    diagonal(r);
    if (allow_grow) {
        const int64_t L = sse_cutoff_target((int64_t)ops.size(), n);
        if (L > 0) {
            // re-place the operators uniformly in a longer string, keeping their order; the vertex list keeps its
            // order, so only the slots change
            std::vector<int64_t> nw(L, 0);
            int64_t need = n, left = L;
            size_t qv = 0;
            for (int64_t p = 0; p < L && need > 0; ++p, --left)
                if (r.uniform() * double(left) < double(need)) { nw[p] = ops[vpos_[qv]]; vpos_[qv] = p; ++qv; --need; }
            ops.swap(nw);
            ++grow_events;
        }
    }
    close_links();
    loop_update(r);
    write_back(r);
    ++sweeps;
}

void SseGeneral::measure(std::vector<double>& out) const {
    const GsseTables& t = *T;
    const double N = t.N, nn = double(n);
    out.clear();
    out.push_back(nn);
    out.push_back(nn * nn);
    out.push_back((t.shift - nn / beta) / N);
    out.push_back(M0_ / N);
    const double M2 = n ? sM2_ / nn : M0_ * M0_;
    out.push_back(M2 / N);
    const double Xz = n ? beta / (nn * (nn + 1)) * (sM_ * sM_ + sM2_) : beta * M0_ * M0_;
    out.push_back(Xz / N);
    if (!t.pattern.empty()) {
        out.push_back(Ms0_ / N);
        out.push_back((n ? sMs2_ / nn : Ms0_ * Ms0_) / N);
        out.push_back((n ? beta / (nn * (nn + 1)) * (sMs_ * sMs_ + sMs2_) : beta * Ms0_ * Ms0_) / N);
    }
    for (double m : t.sectors) {
        const double w = std::abs(M0_ - m) < 1e-9 ? 1.0 : 0.0;
        out.push_back(w);
        out.push_back(w * nn);
    }
}

std::string SseGeneral::check() const {
    const GsseTables& t = *T;
    int64_t cnt = 0;
    std::vector<uint8_t> cur = q;
    for (size_t p = 0; p < ops.size(); ++p) {
        const int64_t op = ops[p];
        if (!op) continue;
        ++cnt;
        const int b = int((op - 1) / t.Amax), ab = int((op - 1) % t.Amax);
        if (b < 0 || b >= (int)t.bonds.size()) return "bond index out of range";
        const GBond& bd = t.bonds[b];
        const GVertexType& ty = t.types[bd.type];
        if (ab >= ty.D) return "above index out of range";
        const int be = bd.ns == 2 ? cur[bd.s[0]] + ty.d[0] * cur[bd.s[1]] : cur[bd.s[0]];
        if (!(ty.W[be + ty.D * ab] > 0)) return "operator with zero weight at slot " + std::to_string(p);
        for (int k = 0; k < bd.ns; ++k) cur[bd.s[k]] = (uint8_t)(k == 0 ? ab % ty.d[0] : ab / ty.d[0]);
    }
    if (cnt != n) return "operator count mismatch";
    if (cur != q) return "the propagated state is not periodic";
    for (int s = 0; s < t.N; ++s) if (q[s] > t.twoS[s]) return "level out of range";
    return "";
}

}  // namespace qmc
