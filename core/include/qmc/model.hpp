// Model layer: one Hamiltonian definition for every method and for ED. Spins S = 1/2 in the S^z basis,
// bit i of a basis state = 1 means site i up. Terms (amplitude per object):
//   zz  : J S^z_i S^z_j            hz : h S^z_i
//   hop : -t (S+_i S-_j + h.c.)    hx : -lam (S+_i + S-_i)
//   loop: -K (O_l + O_l^dag), O_l flips an alternating loop (sites in cyclic order)
//   plus an explicit constant. A gauge g_i = +-1 (basis sign change) enters only the sign certificate.
#pragma once
#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "qmc/lattice.hpp"

namespace qmc {

struct Term {
    std::string kind;                       // zz hz hop hx loop
    std::vector<std::vector<int>> sites;
    std::vector<double> amp;
};

class Model {
public:
    explicit Model(int n_sites) : n(n_sites) {}
    int n;
    std::vector<Term> terms;
    double constant = 0.0;
    std::vector<int> gauge;                 // empty: trivial
    std::string hilbert = "full";           // full | fixed_sz | ice   (constraint metadata, used by the methods)
    int n_up = -1;                          // for fixed_sz

    void add(const std::string& kind, std::vector<std::vector<int>> sites, std::vector<double> amp) {
        static const char* K[] = {"zz", "hz", "hop", "hx", "loop"};
        int arity = 0;
        for (int k = 0; k < 5; ++k) if (kind == K[k]) arity = (k == 1 || k == 3) ? 1 : (k == 4 ? -1 : 2);
        if (!arity) throw std::invalid_argument("unknown term kind '" + kind + "'");
        if (sites.size() != amp.size()) throw std::invalid_argument("one amplitude per object");
        for (auto& s : sites) {
            if (arity > 0 && (int)s.size() != arity) throw std::invalid_argument(kind + ": wrong number of sites");
            if (arity < 0 && (s.size() < 4 || s.size() % 2)) throw std::invalid_argument("loop: even length >= 4");
            for (int x : s) if (x < 0 || x >= n) throw std::invalid_argument(kind + ": site out of range");
        }
        terms.push_back({kind, std::move(sites), std::move(amp)});
    }

    int g(int i) const { return gauge.empty() ? 1 : gauge[i]; }

    // Off-diagonal elements after the gauge must all be <= 0. Returns one line per offending term (empty: sign-free).
    std::vector<std::string> sign_problems() const {
        std::vector<std::string> bad;
        for (size_t t = 0; t < terms.size(); ++t) {
            const Term& T = terms[t];
            if (T.kind == "zz" || T.kind == "hz") continue;
            int nbad = 0;
            for (size_t o = 0; o < T.sites.size(); ++o) {
                int sg = 1;
                for (int x : T.sites[o]) sg *= g(x);
                if (-T.amp[o] * sg > 0) ++nbad;
            }
            if (nbad) bad.push_back("term " + std::to_string(t) + " (" + T.kind + "): " + std::to_string(nbad) + " of " +
                                    std::to_string(T.sites.size()) + " objects have a positive off-diagonal element");
        }
        return bad;
    }
    bool is_sign_free() const { return sign_problems().empty(); }

    std::string canonical() const {
        std::string s = "qmc-model-v1 n=" + std::to_string(n) + " hilbert=" + hilbert + " n_up=" + std::to_string(n_up);
        char buf[40];
        std::snprintf(buf, sizeof buf, " const=%.17g", constant);
        s += buf;
        s += " gauge=";
        for (int i = 0; i < n; ++i) s += g(i) > 0 ? '+' : '-';
        for (const Term& T : terms) {
            s += "\n" + T.kind;
            for (size_t o = 0; o < T.sites.size(); ++o) {
                s += " [";
                for (int x : T.sites[o]) s += std::to_string(x) + ",";
                std::snprintf(buf, sizeof buf, "%.17g]", T.amp[o]);
                s += buf;
            }
        }
        return s;
    }
    std::string hash() const {          // FNV-1a 64 of canonical()
        uint64_t h = 1469598103934665603ULL;
        for (unsigned char c : canonical()) { h ^= c; h *= 1099511628211ULL; }
        char buf[17];
        std::snprintf(buf, sizeof buf, "%016llx", (unsigned long long)h);
        return buf;
    }

    // Physical matrix elements (no gauge) on a basis state, n <= 64.
    double diag(uint64_t x) const {
        double e = constant;
        auto sz = [&](int i) { return (x >> i & 1) ? 0.5 : -0.5; };
        for (const Term& T : terms) {
            if (T.kind == "zz")
                for (size_t o = 0; o < T.sites.size(); ++o) e += T.amp[o] * sz(T.sites[o][0]) * sz(T.sites[o][1]);
            else if (T.kind == "hz")
                for (size_t o = 0; o < T.sites.size(); ++o) e += T.amp[o] * sz(T.sites[o][0]);
        }
        return e;
    }
    void offdiag(uint64_t x, std::vector<std::pair<uint64_t, double>>& out) const {
        out.clear();
        for (const Term& T : terms) {
            for (size_t o = 0; o < T.sites.size(); ++o) {
                const auto& s = T.sites[o];
                if (T.kind == "hop") {
                    if ((x >> s[0] & 1) != (x >> s[1] & 1)) out.push_back({x ^ (1ULL << s[0]) ^ (1ULL << s[1]), -T.amp[o]});
                } else if (T.kind == "hx") {
                    out.push_back({x ^ (1ULL << s[0]), -T.amp[o]});
                } else if (T.kind == "loop") {
                    bool alt = true;
                    uint64_t m = 0;
                    for (size_t q = 0; q < s.size(); ++q) {
                        alt = alt && ((x >> s[q] & 1) != (x >> s[(q + 1) % s.size()] & 1));
                        m |= 1ULL << s[q];
                    }
                    if (alt) out.push_back({x ^ m, -T.amp[o]});
                }
            }
        }
    }
};

// Pyrochlore XXZ (+ uniform field h along local z and transverse E_g field lam), energies in units of Jzz:
// H = Jzz sum S^z S^z - Jpm sum (S+S- + h.c.) - h sum S^z - lam sum (S+ + S-), bonds = the 6 pairs of every
// tetrahedron (3N bonds).
inline Model pyrochlore_xxz(const Cluster& c, double Jzz, double Jpm, double h = 0.0, double lam = 0.0) {
    if (!c.is_pyrochlore()) throw std::invalid_argument("pyrochlore_xxz needs a pyrochlore cluster");
    std::vector<std::vector<int>> b;
    for (const auto& t : c.tets)
        for (int x = 0; x < 4; ++x)
            for (int y = x + 1; y < 4; ++y) b.push_back({std::min(t[x], t[y]), std::max(t[x], t[y])});
    Model m(c.n);
    m.add("zz", b, std::vector<double>(b.size(), Jzz));
    if (Jpm != 0) m.add("hop", b, std::vector<double>(b.size(), Jpm));
    std::vector<std::vector<int>> s;
    for (int i = 0; i < c.n; ++i) s.push_back({i});
    if (h != 0) m.add("hz", s, std::vector<double>(c.n, -h));
    if (lam != 0) m.add("hx", s, std::vector<double>(c.n, lam));
    return m;
}

// XXZ on one neighbour shell of any lattice: H = Jz sum S^z S^z + Jxy sum (S^x S^x + S^y S^y) - h sum S^z.
// hop amplitude t = -Jxy/2. For bipartite lattices with Jxy > 0 the sublattice gauge makes it sign-free.
inline Model xxz(const Cluster& c, int shell, double Jz, double Jxy, double h = 0.0) {
    std::vector<std::vector<int>> b;
    for (const Bond& x : c.bonds(shell)) b.push_back({x.i, x.j});
    Model m(c.n);
    m.add("zz", b, std::vector<double>(b.size(), Jz));
    if (Jxy != 0) m.add("hop", b, std::vector<double>(b.size(), -Jxy / 2));
    if (h != 0) {
        std::vector<std::vector<int>> s;
        for (int i = 0; i < c.n; ++i) s.push_back({i});
        m.add("hz", s, std::vector<double>(c.n, -h));
    }
    return m;
}

}  // namespace qmc
