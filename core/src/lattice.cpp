#include "qmc/lattice.hpp"

#include <algorithm>
#include <cmath>
#include <functional>
#include <set>
#include <sstream>
#include <stdexcept>

#include "qmc/rng.hpp"

namespace qmc {

namespace {
const double S3 = std::sqrt(3.0);
const Vec3 PYRO_SUB[4] = {{0, 0, 0}, {0, .25, .25}, {.25, 0, .25}, {.25, .25, 0}};
const IVec3 PYRO_E[4] = {{-1, -1, -1}, {-1, 1, 1}, {1, -1, 1}, {1, 1, -1}};   // 8 (SUB_b - (1,1,1)/8)
const IMat3 CUBIC = {{{-1, 1, 1}, {1, -1, 1}, {1, 1, -1}}};

template <class A>
std::array<Vec3, 3> inverse3(const A& m) {
    const double det = m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1]) -
                       m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0]) +
                       m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0]);
    if (std::abs(det) < 1e-12) throw std::invalid_argument("singular 3x3 matrix");
    std::array<Vec3, 3> r{};
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j) {
            const int i1 = (j + 1) % 3, i2 = (j + 2) % 3, j1 = (i + 1) % 3, j2 = (i + 2) % 3;
            r[i][j] = (m[i1][j1] * m[i2][j2] - m[i1][j2] * m[i2][j1]) / det;
        }
    return r;
}
template <class V, class A>
Vec3 rowmul(const V& v, const A& m) {
    Vec3 r{0, 0, 0};
    for (int i = 0; i < 3; ++i)
        for (int k = 0; k < 3; ++k) r[k] += double(v[i]) * double(m[i][k]);
    return r;
}
double norm(const Vec3& v) { return std::sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]); }
int idet(const IMat3& m) {
    return m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1]) - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0]) +
           m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0]);
}
}  // namespace

UnitCell unit_cell(const std::string& name) {
    UnitCell u;
    u.name = name;
    u.a = {{{1, 0, 0}, {0, 1, 0}, {0, 0, 1}}};
    if (name == "chain") {
        u.dim = 1; u.basis = {{0, 0, 0}};
    } else if (name == "square") {
        u.dim = 2; u.basis = {{0, 0, 0}};
    } else if (name == "triangular") {
        u.dim = 2; u.a[1] = {0.5, S3 / 2, 0}; u.basis = {{0, 0, 0}};
    } else if (name == "honeycomb") {
        u.dim = 2; u.a[1] = {0.5, S3 / 2, 0}; u.basis = {{0, 0, 0}, {0.5, S3 / 6, 0}};
    } else if (name == "kagome") {
        u.dim = 2; u.a[1] = {0.5, S3 / 2, 0}; u.basis = {{0, 0, 0}, {0.5, 0, 0}, {0.25, S3 / 4, 0}};
    } else if (name == "pyrochlore") {
        u.dim = 3; u.a = {{{0, .5, .5}, {.5, 0, .5}, {.5, .5, 0}}};
        u.basis.assign(PYRO_SUB, PYRO_SUB + 4);
    } else {
        throw std::invalid_argument("unknown lattice '" + name + "'");
    }
    return u;
}

Cluster::Cluster(const UnitCell& u, const IMat3& m) : uc(u), M(m) {
    for (int k = u.dim; k < 3; ++k)
        for (int i = 0; i < 3; ++i)
            if (M[k][i] != (i == k) || M[i][k] != (i == k))
                throw std::invalid_argument("supercell matrix must be the identity in unused dimensions");
    const int det = idet(M);
    if (det == 0) throw std::invalid_argument("singular supercell matrix");
    ncell = std::abs(det);
    Minv_ = inverse3(M);
    for (int k = 0; k < 3; ++k) T_[k] = rowmul(M[k], uc.a);
    Tinv_ = inverse3(T_);
    IVec3 lo{0, 0, 0}, hi{0, 0, 0};
    for (int mask = 0; mask < 8; ++mask)
        for (int k = 0; k < 3; ++k) {
            int s = 0;
            for (int r = 0; r < 3; ++r)
                if (mask >> r & 1) s += M[r][k];
            lo[k] = std::min(lo[k], s); hi[k] = std::max(hi[k], s);
        }
    for (int x = lo[0]; x <= hi[0]; ++x)
        for (int y = lo[1]; y <= hi[1]; ++y)
            for (int z = lo[2]; z <= hi[2]; ++z) {
                const Vec3 f = rowmul(IVec3{x, y, z}, Minv_);
                bool in = true;
                for (double v : f) in = in && v >= -1e-9 && v < 1 - 1e-9;
                if (in) { cell_index_[{x, y, z}] = (int)cell.size(); cell.push_back({x, y, z}); }
            }
    if ((int)cell.size() != ncell) throw std::logic_error("cell enumeration failed");
    const int nb = (int)uc.basis.size();
    n = ncell * nb;
    for (int c = 0; c < ncell; ++c)
        for (int b = 0; b < nb; ++b) {
            Vec3 r = rowmul(cell[c], uc.a);
            for (int k = 0; k < 3; ++k) r[k] += uc.basis[b][k];
            pos.push_back(r);
            sub.push_back(b);
        }
    if (is_pyrochlore()) build_pyrochlore();
}

Cluster Cluster::named(const std::string& spec) {
    const auto colon = spec.find(':');
    if (colon == std::string::npos) throw std::invalid_argument("cluster spec needs ':' (e.g. pyrochlore:L=2)");
    const std::string lat = spec.substr(0, colon), arg = spec.substr(colon + 1);
    UnitCell u = unit_cell(lat);
    IMat3 m = {{{1, 0, 0}, {0, 1, 0}, {0, 0, 1}}};
    if (arg.rfind("M=", 0) == 0) {
        std::stringstream ss(arg.substr(2));
        std::string row;
        for (int r = 0; r < 3 && std::getline(ss, row, ';'); ++r) {
            std::stringstream rs(row);
            std::string v;
            for (int c = 0; c < 3 && std::getline(rs, v, ','); ++c) m[r][c] = std::stoi(v);
        }
    } else if (arg.rfind("L=", 0) == 0) {
        const int L = std::stoi(arg.substr(2));
        for (int k = 0; k < 3; ++k)
            for (int i = 0; i < 3; ++i)
                m[k][i] = (lat == "pyrochlore") ? L * CUBIC[k][i] : (k < u.dim && i == k ? L : (i == k));
    } else if (arg.rfind("N=", 0) == 0 && lat == "pyrochlore") {
        const int N = std::stoi(arg.substr(2));
        if (N == 32) m = {{{2, 0, 0}, {0, 2, 0}, {0, 0, 2}}};
        else if (N == 64) m = {{{3, -1, -1}, {-1, 3, -1}, {-1, -1, 3}}};
        else {
            const int L = (int)std::lround(std::cbrt(N / 16.0));
            if (16 * L * L * L != N) throw std::invalid_argument("pyrochlore N must be 32, 64 or 16 L^3");
            for (int k = 0; k < 3; ++k)
                for (int i = 0; i < 3; ++i) m[k][i] = L * CUBIC[k][i];
        }
    } else {
        throw std::invalid_argument("bad cluster spec '" + spec + "'");
    }
    return Cluster(u, m);
}

IVec3 Cluster::reduce(IVec3 c) const {
    const Vec3 f = rowmul(c, Minv_);
    for (int k = 0; k < 3; ++k) {
        const int nk = (int)std::floor(f[k] + 1e-9);
        for (int i = 0; i < 3; ++i) c[i] -= nk * M[k][i];
    }
    return c;
}

int Cluster::site(IVec3 c, int b) const {
    auto it = cell_index_.find(reduce(c));
    if (it == cell_index_.end()) throw std::logic_error("cell reduction failed");
    return it->second * (int)uc.basis.size() + b;
}

Vec3 Cluster::min_image(Vec3 d) const {
    Vec3 f = rowmul(d, Tinv_);
    for (double& v : f) v -= std::round(v);
    return rowmul(f, T_);
}

namespace {
// all (dn, b', d) neighbours of basis site b within |dn| <= R in the used dimensions
template <class F>
void each_neighbour(const UnitCell& u, int b, F&& f) {
    const int R = 3;
    const int r1 = u.dim >= 2 ? R : 0, r2 = u.dim >= 3 ? R : 0;
    for (int x = -R; x <= R; ++x)
        for (int y = -r1; y <= r1; ++y)
            for (int z = -r2; z <= r2; ++z)
                for (int b2 = 0; b2 < (int)u.basis.size(); ++b2) {
                    Vec3 d = rowmul(IVec3{x, y, z}, u.a);
                    for (int k = 0; k < 3; ++k) d[k] += u.basis[b2][k] - u.basis[b][k];
                    f(IVec3{x, y, z}, b2, d);
                }
}
}  // namespace

std::vector<double> Cluster::shell_distances(int nshell) const {
    std::vector<double> all;
    for (int b = 0; b < (int)uc.basis.size(); ++b)
        each_neighbour(uc, b, [&](IVec3, int, const Vec3& d) {
            const double r = norm(d);
            if (r > 1e-9) all.push_back(r);
        });
    std::sort(all.begin(), all.end());
    std::vector<double> sh;
    for (double r : all)
        if (sh.empty() || r - sh.back() > 1e-6) sh.push_back(r);
    if ((int)sh.size() > nshell) sh.resize(nshell);
    return sh;
}

std::vector<Bond> Cluster::bonds(int shell) const {
    if (shell < 1) throw std::invalid_argument("shell numbering starts at 1");
    const double r0 = shell_distances(shell).at(shell - 1);
    std::vector<Bond> out;
    for (int i = 0; i < n; ++i) {
        const IVec3 c = cell[i / uc.basis.size()];
        each_neighbour(uc, sub[i], [&](IVec3 dn, int b2, const Vec3& d) {
            if (std::abs(norm(d) - r0) > 1e-6) return;
            const int j = site({c[0] + dn[0], c[1] + dn[1], c[2] + dn[2]}, b2);
            if (j == i) throw std::invalid_argument("cluster too small: site bonded to its own image");
            if (i < j) out.push_back({i, j, d});
        });
    }
    return out;
}

void Cluster::build_pyrochlore() {
    tets.clear();
    for (int c = 0; c < ncell; ++c) tets.push_back({4 * c, 4 * c + 1, 4 * c + 2, 4 * c + 3});
    for (int c = 0; c < ncell; ++c) {
        const IVec3 x = cell[c];
        tets.push_back({site(x, 0), site({x[0] - 1, x[1], x[2]}, 1), site({x[0], x[1] - 1, x[2]}, 2),
                        site({x[0], x[1], x[2] - 1}, 3)});
    }
    site_tets.assign(n, {-1, -1});
    for (int t = 0; t < (int)tets.size(); ++t)
        for (int s : tets[t]) {
            int& slot = site_tets[s][t < ncell ? 0 : 1];
            if (slot != -1) throw std::logic_error("site in two tetrahedra of the same kind");
            slot = t;
        }
    for (auto& st : site_tets)
        if (st[0] < 0 || st[1] < 0) throw std::logic_error("site without two tetrahedra");
}

std::vector<Loop> Cluster::loops(int max_len) const {
    if (!is_pyrochlore()) throw std::invalid_argument("loops(): pyrochlore only");
    struct Edge { int u, s; Vec3 d; };
    const int nt = (int)tets.size();
    std::vector<std::vector<Edge>> adj(nt);
    for (int s = 0; s < n; ++s) {
        Vec3 d;
        for (int k = 0; k < 3; ++k) d[k] = 2 * (PYRO_SUB[sub[s]][k] - 0.125);   // up -> down through s
        const int up = site_tets[s][0], dn = site_tets[s][1];
        adj[up].push_back({dn, s, d});
        adj[dn].push_back({up, s, {-d[0], -d[1], -d[2]}});
    }
    std::map<std::vector<int>, int> seen;
    std::vector<Loop> out;
    std::vector<int> pt, ps;
    std::vector<char> on_t(nt, 0), on_s(n, 0);
    std::function<void(int, int, Vec3)> dfs = [&](int start, int t, Vec3 disp) {
        if ((int)ps.size() >= max_len) return;
        for (const Edge& e : adj[t]) {
            if (on_s[e.s]) continue;
            if (e.u == start && ps.size() >= 2) {
                std::vector<int> key(ps);
                key.push_back(e.s);
                const Vec3 w{disp[0] + e.d[0], disp[1] + e.d[1], disp[2] + e.d[2]};
                const bool wind = std::abs(w[0]) + std::abs(w[1]) + std::abs(w[2]) > 1e-6;
                std::vector<int> order = key;
                std::sort(key.begin(), key.end());
                auto it = seen.find(key);
                if (it == seen.end()) {
                    seen[key] = (int)out.size();
                    out.push_back({order, -1, wind});
                } else {
                    out[it->second].winding = out[it->second].winding && wind;
                }
            } else if (e.u > start && !on_t[e.u]) {
                on_t[e.u] = 1; on_s[e.s] = 1; pt.push_back(e.u); ps.push_back(e.s);
                dfs(start, e.u, {disp[0] + e.d[0], disp[1] + e.d[1], disp[2] + e.d[2]});
                on_t[e.u] = 0; on_s[e.s] = 0; pt.pop_back(); ps.pop_back();
            }
        }
    };
    for (int t = 0; t < nt; ++t) { on_t[t] = 1; dfs(t, t, {0, 0, 0}); on_t[t] = 0; }

    // classification: an 8-site loop is two hexagons sharing a bond; a 10-site loop is two hexagons sharing a site
    // (type 2) or three hexagons in a chain (type 3)
    const int W = (n + 63) / 64;
    using Bits = std::vector<uint64_t>;
    auto bits = [&](const std::vector<int>& s) { Bits b(W, 0); for (int x : s) b[x >> 6] |= 1ULL << (x & 63); return b; };
    auto pc_and = [&](const Bits& a, const Bits& b) { int c = 0; for (int k = 0; k < W; ++k) c += __builtin_popcountll(a[k] & b[k]); return c; };
    auto x_eq = [&](const Bits& a, const Bits& b, const Bits& c) { for (int k = 0; k < W; ++k) if ((a[k] ^ b[k]) != c[k]) return false; return true; };
    std::vector<int> hex;
    std::vector<Bits> hb;
    std::vector<std::vector<int>> by_site(n);
    for (int l = 0; l < (int)out.size(); ++l)
        if (!out[l].winding && out[l].sites.size() == 6) {
            out[l].type = 0;
            for (int s : out[l].sites) by_site[s].push_back((int)hex.size());
            hex.push_back(l); hb.push_back(bits(out[l].sites));
        }
    for (Loop& L : out) {
        if (L.winding || L.sites.size() == 6) continue;
        std::set<int> cs;
        for (int s : L.sites) cs.insert(by_site[s].begin(), by_site[s].end());
        const std::vector<int> cand(cs.begin(), cs.end());
        const Bits c = bits(L.sites);
        int inner2 = 0;
        bool share1 = false;
        for (size_t i = 0; i < cand.size(); ++i)
            for (size_t j = i + 1; j < cand.size(); ++j)
                if (x_eq(hb[cand[i]], hb[cand[j]], c)) {
                    const int ov = pc_and(hb[cand[i]], hb[cand[j]]);
                    inner2 += ov == 2; share1 = share1 || ov == 1;
                }
        if (L.sites.size() == 8 && inner2 == 2) { L.type = 1; continue; }
        if (L.sites.size() != 10) continue;
        if (share1) { L.type = 2; continue; }
        bool chain = false;
        for (size_t i = 0; i < cand.size() && !chain; ++i)
            for (size_t j = i + 1; j < cand.size() && !chain; ++j) {
                const Bits &a = hb[cand[i]], &b = hb[cand[j]];
                if (pc_and(a, b) != 2) continue;
                Bits ab(W);
                for (int k = 0; k < W; ++k) ab[k] = a[k] ^ b[k];
                for (size_t h = 0; h < cand.size() && !chain; ++h)
                    if (h != i && h != j && x_eq(ab, hb[cand[h]], c)) chain = true;
            }
        if (chain) L.type = 3;
    }
    return out;
}

std::vector<int> Cluster::site_order(const std::string& code) const {
    if (!is_pyrochlore()) throw std::invalid_argument("site orders exist for the pyrochlore only");
    std::vector<int> p;
    if (code == "cubic") {
        const int L = M[0][1];
        for (int k = 0; k < 3; ++k)
            for (int i = 0; i < 3; ++i)
                if (L < 1 || M[k][i] != L * CUBIC[k][i])
                    throw std::invalid_argument("the cubic order needs an L^3 conventional-cube cluster");
        const double FCC[4][3] = {{0, 0, 0}, {0, .5, .5}, {.5, 0, .5}, {.5, .5, 0}};
        for (int cx = 0; cx < L; ++cx)
            for (int cy = 0; cy < L; ++cy)
                for (int cz = 0; cz < L; ++cz)
                    for (int f = 0; f < 4; ++f)
                        for (int m = 0; m < 4; ++m) {
                            const Vec3 R{cx + FCC[f][0], cy + FCC[f][1], cz + FCC[f][2]};
                            const Vec3 nf = rowmul(R, CUBIC);   // cartesian -> fcc primitive coordinates
                            p.push_back(site({(int)std::lround(nf[0]), (int)std::lround(nf[1]), (int)std::lround(nf[2])}, m));
                        }
    } else if (code == "primitive_scan") {
        int R = 0;
        for (auto& r : M) for (int v : r) R += std::abs(v);
        R *= 2;
        std::set<IVec3> seen;
        for (int i = -R; i <= R; ++i)
            for (int j = -R; j <= R; ++j)
                for (int k = -R; k <= R; ++k) {
                    const IVec3 c = reduce({i, j, k});
                    if (seen.insert(c).second)
                        for (int b = 0; b < 4; ++b) p.push_back(site(c, b));
                }
    } else {
        throw std::invalid_argument("unknown site order '" + code + "' (cubic, primitive_scan)");
    }
    if ((int)p.size() != n) throw std::logic_error("site order has the wrong length");
    return p;
}

// ------------------------------------------------------------------------------------------------ ice sampler
IceSampler::IceSampler(const Cluster& c) : cl(c), spins(c.n, 1) {
    if (!c.is_pyrochlore()) throw std::invalid_argument("IceSampler: pyrochlore only");
    visit_.assign(c.tets.size(), -2);
    set_ordered();
}

void IceSampler::set_ordered() {
    for (int s = 0; s < cl.n; ++s) spins[s] = cl.sub[s] < 2 ? 1 : -1;
}

bool IceSampler::is_ice() const {
    for (const auto& t : cl.tets)
        if (spins[t[0]] + spins[t[1]] + spins[t[2]] + spins[t[3]] != 0) return false;
    return true;
}

IVec3 IceSampler::polarization() const {
    IVec3 P{0, 0, 0};
    for (int s = 0; s < cl.n; ++s)
        for (int k = 0; k < 3; ++k) P[k] += spins[s] * PYRO_E[cl.sub[s]][k];
    return P;
}

int IceSampler::loop_move(Rng& rng, bool allow_winding) {
    const int s0 = (int)rng.below(cl.n);
    const int e0 = (int)rng.below(2);
    const int tin = cl.site_tets[s0][e0], tout = cl.site_tets[s0][1 - e0];
    std::vector<int> path{s0}, exit_tet{tout}, touched{tin, tout};
    visit_[tin] = -1; visit_[tout] = 0;
    int result = 0;
    while (true) {
        const int cur = path.back(), T = exit_tet.back();
        int cand[4], nc = 0;
        for (int j : cl.tets[T])
            if (spins[j] == -spins[cur]) cand[nc++] = j;
        if (nc != 2) {
            for (int t : touched) visit_[t] = -2;
            throw std::logic_error("IceSampler: state violates the ice rule");
        }
        const int j = cand[rng.below(2)];
        const int Tn = cl.site_tets[j][0] == T ? cl.site_tets[j][1] : cl.site_tets[j][0];
        path.push_back(j);
        if (visit_[Tn] != -2) {
            const int first = visit_[Tn] + 1, last = (int)path.size() - 1;
            Vec3 w{0, 0, 0};
            for (int q = first; q <= last; ++q) {
                const int s = path[q];
                const int entry = q == 0 ? tin : exit_tet[q - 1];
                const double sg = entry < cl.ncell ? 1.0 : -1.0;       // up -> down is +2 (SUB - c)
                for (int k = 0; k < 3; ++k) w[k] += sg * 2 * (PYRO_SUB[cl.sub[s]][k] - 0.125);
            }
            const bool wind = std::abs(w[0]) + std::abs(w[1]) + std::abs(w[2]) > 1e-6;
            if (!wind || allow_winding) {
                for (int q = first; q <= last; ++q) spins[path[q]] = -spins[path[q]];
                result = last - first + 1;
            }
            break;
        }
        visit_[Tn] = (int)path.size() - 1;
        exit_tet.push_back(Tn);
        touched.push_back(Tn);
    }
    for (int t : touched) visit_[t] = -2;
    return result;
}

bool IceSampler::sample(Rng& rng, int sweeps, const IVec3* sector, int max_tries) {
    const int per = std::max(1, cl.n / 2);
    for (int s = 0; s < sweeps * per; ++s) loop_move(rng, true);
    if (!sector) return true;
    for (int tries = 0; polarization() != *sector; ++tries) {
        if (tries >= max_tries) return false;
        for (int s = 0; s < per; ++s) loop_move(rng, true);
    }
    for (int s = 0; s < sweeps * per; ++s) loop_move(rng, false);
    return true;
}

int IceSampler::n_flippable_hexagons(const std::vector<Loop>& hexes) const {
    int c = 0;
    for (const Loop& h : hexes) {
        bool alt = true;
        const size_t m = h.sites.size();
        for (size_t q = 0; q < m && alt; ++q) alt = spins[h.sites[q]] == -spins[h.sites[(q + 1) % m]];
        c += alt;
    }
    return c;
}

}  // namespace qmc
