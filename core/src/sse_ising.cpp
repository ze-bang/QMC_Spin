// SSE for transverse-field Ising models: see qmc/sse_ising.hpp for the representation and the updates.
#include "qmc/sse_ising.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <map>
#include <stdexcept>

namespace qmc {

// ---------------------------------------------------------------------------------------------------------------
IsingTables::IsingTables(const Model& m, const std::vector<std::vector<int>>& plaquettes, const IsingMeasure& ms,
                         double eps_, bool tet_pairs_)
    : N(m.n), eps(eps_), tet_pairs(tet_pairs_), meas(ms) {
    if (eps < 0) throw std::invalid_argument("eps must be >= 0");
    lam.assign(N, 0.0);
    hz.assign(N, 0.0);
    size_t nzz_obj = 0;
    for (const Term& t : m.terms) {
        if (t.kind == "zz") nzz_obj += t.sites.size();
        else if (t.kind != "hz" && t.kind != "hx")
            throw std::invalid_argument("the SSE-Ising engine takes zz, hz and hx terms only, not '" + t.kind +
                                        "' (J+- hopping needs directed loops: not in this engine)");
    }
    if (!meas.zzclass.empty() && meas.zzclass.size() != nzz_obj)
        throw std::invalid_argument("IsingMeasure.zzclass needs one entry per zz object");
    if (meas.class_names.empty()) meas.class_names = {"zz"};
    if (meas.group_names.empty()) meas.group_names = {"all"};
    if (meas.group.empty()) meas.group.assign(N, 0);
    if (meas.mw.empty()) meas.mw.assign(N, 1.0);
    if (!(meas.mnorm > 0)) meas.mnorm = N;
    if (!(meas.cnorm > 0)) meas.cnorm = N;
    if ((int)meas.group.size() != N || (int)meas.mw.size() != N) throw std::invalid_argument("IsingMeasure: per-site sizes");
    group_size.assign(meas.group_names.size(), 0);
    for (int g : meas.group) {
        if (g < 0 || g >= (int)group_size.size()) throw std::invalid_argument("IsingMeasure: group out of range");
        ++group_size[g];
    }
    size_t zi = 0;
    for (const Term& t : m.terms)
        for (size_t o = 0; o < t.sites.size(); ++o) {
            const auto& s = t.sites[o];
            if (t.kind == "zz") {
                if (s[0] == s[1]) throw std::invalid_argument("zz on one site");
                const int c = meas.zzclass.empty() ? 0 : meas.zzclass[zi];
                if (c < 0 || c >= (int)meas.class_names.size()) throw std::invalid_argument("zz class out of range");
                zz.push_back({s[0], s[1], t.amp[o], c});
                ++zi;
            } else if (t.kind == "hz") hz[s[0]] += t.amp[o];
            else lam[s[0]] += t.amp[o];
        }
    shift = constant = m.constant;
    w.resize(N);
    for (int i = 0; i < N; ++i) { w[i] = std::abs(lam[i]); shift += w[i]; }
    nbr.assign(N, {});
    for (const auto& b : zz) {
        nbr[b.i].push_back({double(b.j), b.J, double(b.cls)});
        nbr[b.j].push_back({double(b.i), b.J, double(b.cls)});
    }

    // plaquettes and the assignment of zz bonds and hz shares
    std::vector<std::vector<int>> P = plaquettes;
    if (P.empty()) {
        std::map<std::pair<int, int>, int> seen;
        for (const auto& b : zz) {
            auto key = std::make_pair(std::min(b.i, b.j), std::max(b.i, b.j));
            if (!seen.count(key)) { seen[key] = (int)P.size(); P.push_back({key.first, key.second}); }
        }
    }
    std::vector<std::vector<int>> of_site(N);
    auto add_plaq = [&](const std::vector<int>& s) {
        if (s.empty() || s.size() > 6) throw std::invalid_argument("plaquettes have 1 to 6 sites");
        for (size_t a = 0; a < s.size(); ++a) {
            if (s[a] < 0 || s[a] >= N) throw std::invalid_argument("plaquette site out of range");
            for (size_t b = 0; b < a; ++b) if (s[a] == s[b]) throw std::invalid_argument("plaquette sites must be distinct");
        }
        IsingPlaquette q;
        q.sites = s;
        for (int x : s) of_site[x].push_back((int)plaq.size());
        plaq.push_back(q);
    };
    for (const auto& s : P) add_plaq(s);
    std::vector<int> zz_plaq(zz.size());
    for (size_t b = 0; b < zz.size(); ++b) {
        int best = -1;
        for (int p : of_site[zz[b].i]) {
            const auto& s = plaq[p].sites;
            if (std::find(s.begin(), s.end(), zz[b].j) == s.end()) continue;
            if (best < 0 || plaq[p].nzz < plaq[best].nzz) best = p;
        }
        if (best < 0) { add_plaq({zz[b].i, zz[b].j}); best = (int)plaq.size() - 1; }
        ++plaq[best].nzz;
        zz_plaq[b] = best;
    }
    for (int i = 0; i < N; ++i)
        if (hz[i] != 0 && of_site[i].empty()) add_plaq({i});
    kmax = 1;
    for (auto& q : plaq) kmax = std::max(kmax, (int)q.sites.size());
    stride = 2 * kmax;
    for (size_t p = 0; p < plaq.size(); ++p) {
        auto& q = plaq[p];
        const int k = (int)q.sites.size();
        q.E.assign(1 << k, 0.0);
        auto slot = [&](int site) { return int(std::find(q.sites.begin(), q.sites.end(), site) - q.sites.begin()); };
        for (int sg = 0; sg < (1 << k); ++sg) {
            auto sz = [&](int l) { return (sg >> l & 1) ? 0.5 : -0.5; };
            double e = 0;
            for (size_t b = 0; b < zz.size(); ++b)
                if (zz_plaq[b] == (int)p) e += zz[b].J * sz(slot(zz[b].i)) * sz(slot(zz[b].j));
            for (int l = 0; l < k; ++l) e += hz[q.sites[l]] / double(of_site[q.sites[l]].size()) * sz(l);
            q.E[sg] = e;
        }
        const double emax = *std::max_element(q.E.begin(), q.E.end()), emin = *std::min_element(q.E.begin(), q.E.end());
        q.C = emax + eps;
        q.Wmax = q.C - emin;
        q.W.resize(q.E.size());
        for (size_t sg = 0; sg < q.E.size(); ++sg) q.W[sg] = q.C - q.E[sg];
        shift += q.C;
    }
    std::vector<double> aw;
    for (size_t p = 0; p < plaq.size(); ++p)
        if (plaq[p].Wmax > 0) { aw.push_back(plaq[p].Wmax); alias_code.push_back(plaq_code((int)p)); }
    for (int i = 0; i < N; ++i)
        if (w[i] > 0) { aw.push_back(w[i]); alias_code.push_back(site_code(i, 0)); }
    Lambda = 0;
    for (double x : aw) Lambda += x;
    alias.build(aw);
}

std::vector<std::string> IsingTables::obs_names() const {
    std::vector<std::string> o = {"n", "n2", "E", "En", "M", "Mn"};
    for (auto& c : meas.class_names) o.push_back("E" + c);
    for (auto& g : meas.group_names) o.push_back("Sz" + g);
    for (auto& g : meas.group_names) o.push_back("Sx" + g);
    for (auto& g : meas.group_names) o.push_back("Ex" + g);
    o.push_back("Ex");
    return o;
}

std::string IsingTables::summary() const {
    char b[256];
    int nsite = 0;
    for (double x : w) nsite += x > 0;
    std::snprintf(b, sizeof b, "sse-ising N=%d plaquettes=%zu kmax=%d zz=%zu sites_with_field_ops=%d Lambda=%.10g shift=%.10g eps=%g tet_pairs=%d",
                  N, plaq.size(), kmax, zz.size(), nsite, Lambda, shift, eps, (int)tet_pairs);
    return b;
}

// ---------------------------------------------------------------------------------------------------------------
SseIsing::SseIsing(const IsingTables& t, double b) : T(&t), beta(b) {
    spin.assign(t.N, 0);
    ops.assign(64, 0);
}

void SseIsing::randomize(Rng& r, int64_t cutoff) {
    for (auto& s : spin) s = (uint8_t)r.below(2);
    ops.assign(std::max<int64_t>(cutoff, 16), 0);
    n = 0;
}

namespace {
struct IsingDiag {                        // sse_diagonal policy for SseIsing
    const IsingTables& t;
    std::vector<uint8_t>& spin;
    bool offdiag(int32_t op) const { return t.is_site(op) && ((op - 1) & 1); }
    void propagate(int32_t op) { spin[(op - 1) >> 1] ^= 1; }
    bool accept(int32_t code, Rng& r) {
        if (t.is_site(code)) return true;
        const auto& q = t.plaq[code - 2 * t.N - 1];
        int b = 0;
        for (size_t l = 0; l < q.sites.size(); ++l) b |= spin[q.sites[l]] << l;
        return r.uniform() * q.Wmax < q.W[b];
    }
};
}  // namespace

void SseIsing::diagonal(Rng& r) {
    IsingDiag pol{*T, spin};
    sse_diagonal(ops, n, beta * T->Lambda, T->alias, T->alias_code, r, pol);
}

void SseIsing::grow(int64_t len, Rng& r) {
    sse_grow(ops, n, len, r);
    ++grow_events;
}

void SseIsing::build_vertices() {
    const IsingTables& t = *T;
    const int N = t.N, S = t.stride;
    vop_.resize(n);
    vpos_.resize(n);
    vbits_.resize(n);
    link_.resize((size_t)n * S);
    first_.assign(N, -1);
    last_.assign(N, -1);
    cur_ = spin;
    auto attach = [&](int s, int64_t leg) {
        if (last_[s] >= 0) { link_[last_[s]] = leg; link_[leg] = last_[s]; }
        else first_[s] = leg;
    };
    int64_t v = 0;
    for (int64_t p = 0; p < (int64_t)ops.size(); ++p) {
        const int32_t op = ops[p];
        if (!op) continue;
        vop_[v] = op;
        vpos_[v] = p;
        const int64_t base = v * S;
        if (t.is_site(op)) {
            const int i = (op - 1) >> 1, f = (op - 1) & 1;
            vbits_[v] = uint8_t(cur_[i] | (f << 1));
            attach(i, base);
            last_[i] = base + 1;
            if (f) cur_[i] ^= 1;
        } else {
            const auto& q = t.plaq[op - 2 * N - 1];
            const int k = (int)q.sites.size();
            int b = 0;
            for (int l = 0; l < k; ++l) {
                const int s = q.sites[l];
                b |= cur_[s] << l;
                attach(s, base + l);
                last_[s] = base + k + l;
            }
            vbits_[v] = (uint8_t)b;
        }
        ++v;
    }
    for (int i = 0; i < N; ++i)
        if (first_[i] >= 0) { link_[first_[i]] = last_[i]; link_[last_[i]] = first_[i]; }
}

void SseIsing::line_updates(Rng& r) {
    const IsingTables& t = *T;
    const int N = t.N, S = t.stride;
    auto ratio = [&](int64_t leg) {                     // plaquette lower leg: weight ratio of flipping its slot
        const int64_t v = leg / S;
        const int l = int(leg % S);
        const auto& q = t.plaq[vop_[v] - 2 * N - 1];
        const int b = vbits_[v];
        return q.W[b ^ (1 << l)] / q.W[b];
    };
    for (int i = 0; i < N; ++i) {
        if (first_[i] < 0) continue;
        wl_.clear();
        sop_.clear();
        int64_t leg = first_[i];
        do {
            const int64_t v = leg / S;
            wl_.push_back(leg);
            if (t.is_site(vop_[v])) { sop_.push_back((int)wl_.size() - 1); leg = link_[leg + 1]; }
            else leg = link_[leg + kv((int)v)];
        } while (leg != first_[i]);
        const int L = (int)wl_.size(), m = (int)sop_.size();
        if (m == 0) {
            double R = 1;
            for (int a = 0; a < L; ++a) R *= ratio(wl_[a]);
            ++line_try;
            if (R >= 1 || r.uniform() < R) {
                ++line_acc;
                for (int a = 0; a < L; ++a) vbits_[wl_[a] / S] ^= uint8_t(1 << (wl_[a] % S));
            }
            continue;
        }
        for (int a = 0; a < m; ++a) {
            const int s0 = sop_[a], s1 = sop_[(a + 1) % m];
            double R = 1;
            for (int x = (s0 + 1) % L; x != s1; x = (x + 1) % L) R *= ratio(wl_[x]);
            ++line_try;
            if (R >= 1 || r.uniform() < R) {
                ++line_acc;
                for (int x = (s0 + 1) % L; x != s1; x = (x + 1) % L) vbits_[wl_[x] / S] ^= uint8_t(1 << (wl_[x] % S));
                vbits_[wl_[s0] / S] ^= 2;                  // segment above s0: its type toggles
                vbits_[wl_[s1] / S] ^= 3;                  // segment below s1: its lower spin and its type toggle
            }
        }
    }
}

void SseIsing::cluster_update(Rng& r) {
    const IsingTables& t = *T;
    const int N = t.N, S = t.stride;
    g0_.resize(n);
    vmask_.assign(n, 0);
    visited_.assign((size_t)n * S, 0);
    for (int64_t v = 0; v < n; ++v) {
        if (t.is_site(vop_[v])) continue;
        const int k = kv((int)v), full = (1 << k) - 1;
        if (k == 4 && t.tet_pairs) {
            const int b = vbits_[v], pc = __builtin_popcount(b);
            if (pc == 2) {                                   // pair each up spin with a down spin (2 ways)
                const int u1 = __builtin_ctz(b), dn = full & ~b;
                const int d1 = __builtin_ctz(dn), d2 = __builtin_ctz(dn & (dn - 1));
                g0_[v] = uint8_t((1 << u1) | (1 << (r.below(2) ? d2 : d1)));
            } else if (pc == 1 || pc == 3) {                 // the minority spin with one of the other three
                const int mbit = pc == 1 ? b : (full & ~b);
                int others = full & ~mbit, pick = (int)r.below(3);
                while (pick--) others &= others - 1;
                g0_[v] = uint8_t(mbit | (others & -others));
            } else g0_[v] = (uint8_t)full;                   // all up or all down: one group
        } else g0_[v] = (uint8_t)full;
    }
    for (int64_t v0 = 0; v0 < n; ++v0) {
        const int nl0 = t.is_site(vop_[v0]) ? 2 : 2 * kv((int)v0);
        for (int l0 = 0; l0 < nl0; ++l0) {
            const int64_t leg0 = v0 * S + l0;
            if (visited_[leg0]) continue;
            visited_[leg0] = 1;
            stack_.assign(1, leg0);
            touched_.clear();
            term_.clear();
            double legs = 0;
            while (!stack_.empty()) {
                const int64_t leg = stack_.back();
                stack_.pop_back();
                ++legs;
                const int64_t nb = link_[leg];
                if (!visited_[nb]) { visited_[nb] = 1; stack_.push_back(nb); }
                const int64_t v = leg / S;
                if (t.is_site(vop_[v])) { term_.push_back(leg); continue; }
                const int k = kv((int)v), full = (1 << k) - 1, l = int(leg % S), slot = l < k ? l : l - k;
                if (vmask_[v] >> slot & 1) continue;
                const int gm = (g0_[v] >> slot & 1) ? g0_[v] : (full & ~g0_[v]);
                if (!vmask_[v]) touched_.push_back((int)v);
                vmask_[v] |= (uint8_t)gm;
                for (int s = 0; s < k; ++s)
                    if (gm >> s & 1)
                        for (int64_t l2 : {v * S + s, v * S + k + s})
                            if (!visited_[l2]) { visited_[l2] = 1; stack_.push_back(l2); }
            }
            double R = 1;
            for (int v : touched_) {
                const auto& q = t.plaq[vop_[v] - 2 * N - 1];
                R *= q.W[vbits_[v] ^ vmask_[v]] / q.W[vbits_[v]];
            }
            ++clusters;
            cluster_legs += legs;
            if (r.uniform() * (1 + R) < R) {
                ++clusters_flipped;
                for (int v : touched_) vbits_[v] ^= vmask_[v];
                for (int64_t leg : term_) vbits_[leg / S] ^= (leg % S == 0) ? 3 : 2;
            }
            for (int v : touched_) vmask_[v] = 0;
        }
    }
}

void SseIsing::write_back(Rng& r) {
    const IsingTables& t = *T;
    const int N = t.N, S = t.stride;
    for (int64_t v = 0; v < n; ++v)
        if (t.is_site(vop_[v])) ops[vpos_[v]] = t.site_code((vop_[v] - 1) >> 1, (vbits_[v] >> 1) & 1);
    for (int i = 0; i < N; ++i) {
        if (first_[i] < 0) { spin[i] = (uint8_t)r.below(2); continue; }   // no operator on i: a free spin
        const int64_t v = first_[i] / S;
        const int l = int(first_[i] % S);
        spin[i] = t.is_site(vop_[v]) ? (vbits_[v] & 1) : (vbits_[v] >> l & 1);
    }
}

void SseIsing::sweep(Rng& r, bool allow_grow) {
    diagonal(r);
    if (allow_grow)
        if (const int64_t len = sse_cutoff_target((int64_t)ops.size(), n)) grow(len, r);
    build_vertices();
    if (updates & 1) line_updates(r);
    if (updates & 2) cluster_update(r);
    write_back(r);
}

void SseIsing::measure(std::vector<double>& o) const {
    // Diagonal quantities are averaged over the n states between operators (for n = 0: the state itself).
    // E is the low-noise estimator <H_d> + <H_x> (time-averaged diagonal energy, H_x = -n_flip/beta); En = -n/beta +
    // shift is the plain SSE one (same mean, larger variance). Mn = M n gives dM/dT = -beta (<M n> - <M><n>).
    // Sx<g> = <S^x_i> averaged over group g, from flip counts weighted 1/(2 beta lam_i): unbiased, but heavy-tailed
    // when some Delta_i << T (a rare flip pair on such a site carries a large weight). Ex<g> = -sum_{i in g} Delta_i
    // <S^x_i> / N_g (flip counts / beta N_g) is the robust transverse energy of the group.
    const IsingTables& t = *T;
    const auto& ms = t.meas;
    const int N = t.N, G = (int)ms.group_names.size(), K = (int)ms.class_names.size();
    std::vector<uint8_t> c = spin;
    auto sz = [&](int i) { return c[i] ? 0.5 : -0.5; };
    double Mr = 0, Hr = t.constant;
    std::vector<double> szr(G, 0), ezr(K, 0), szs(G, 0), ezs(K, 0), sx(G, 0), nfg(G, 0);
    for (int i = 0; i < N; ++i) { Mr += ms.mw[i] * sz(i); szr[ms.group[i]] += sz(i); Hr += t.hz[i] * sz(i); }
    for (const auto& b : t.zz) { ezr[b.cls] += b.J * sz(b.i) * sz(b.j); Hr += b.J * sz(b.i) * sz(b.j); }
    double Ms = 0, Hs = 0;
    int64_t nf = 0;
    if (n == 0) { Ms = Mr; Hs = Hr; szs = szr; ezs = ezr; }
    else {
        for (int32_t op : ops) {
            if (!op) continue;
            Ms += Mr;
            Hs += Hr;
            for (int g = 0; g < G; ++g) szs[g] += szr[g];
            for (int k = 0; k < K; ++k) ezs[k] += ezr[k];
            if (t.is_site(op) && ((op - 1) & 1)) {
                const int i = (op - 1) >> 1;
                const double s = sz(i);
                ++nf;
                ++nfg[ms.group[i]];
                sx[ms.group[i]] += 1.0 / (2.0 * beta * t.lam[i]);
                Mr -= 2 * ms.mw[i] * s;
                szr[ms.group[i]] -= 2 * s;
                Hr -= 2 * t.hz[i] * s;
                for (const auto& nb : t.nbr[i]) {
                    const double d = -2 * nb[1] * s * sz((int)nb[0]);
                    ezr[(int)nb[2]] += d;
                    Hr += d;
                }
                c[i] ^= 1;
            }
        }
        Ms /= n;
        Hs /= n;
        for (auto& x : szs) x /= n;
        for (auto& x : ezs) x /= n;
    }
    o.clear();
    const double M = Ms / ms.mnorm, Hx = -double(nf) / beta;
    o.push_back(double(n));
    o.push_back(double(n) * double(n));
    o.push_back((Hs + Hx) / N);
    o.push_back((-double(n) / beta + t.shift) / N);
    o.push_back(M);
    o.push_back(M * double(n));
    for (int k = 0; k < K; ++k) o.push_back(ezs[k] / ms.cnorm);
    for (int g = 0; g < G; ++g) o.push_back(t.group_size[g] ? szs[g] / t.group_size[g] : 0.0);
    for (int g = 0; g < G; ++g) o.push_back(t.group_size[g] ? sx[g] / t.group_size[g] : 0.0);
    for (int g = 0; g < G; ++g) o.push_back(t.group_size[g] ? -nfg[g] / (beta * t.group_size[g]) : 0.0);
    o.push_back(Hx / N);
}

std::string SseIsing::check() const {
    const IsingTables& t = *T;
    const int N = t.N;
    std::vector<uint8_t> c = spin;
    int64_t cnt = 0;
    for (int32_t op : ops) {
        if (!op) continue;
        ++cnt;
        if (op < 0 || op > 2 * N + (int)t.plaq.size()) return "bad operator code";
        if (t.is_site(op)) {
            if (t.w[(op - 1) >> 1] <= 0) return "site operator on a site without a transverse field";
            if ((op - 1) & 1) c[(op - 1) >> 1] ^= 1;
        } else {
            const auto& q = t.plaq[op - 2 * N - 1];
            int b = 0;
            for (size_t l = 0; l < q.sites.size(); ++l) b |= c[q.sites[l]] << l;
            if (!(q.W[b] > 0)) return "plaquette operator with zero weight";
        }
    }
    if (cnt != n) return "n does not match the operator string";
    if (c != spin) return "the operator string is not periodic";
    return "";
}

// ---------------------------------------------------------------------------------------------------------------
std::vector<double> draw_disorder(const DisorderSpec& d, int n, uint64_t seed, uint64_t realization) {
    Rng r(seed, realization);
    std::vector<double> D(n);
    for (int i = 0; i < n; ++i) {
        if (d.dist == "halflorentz") {
            if (!(d.W > 0) || !(d.cutoff > 0)) throw std::invalid_argument("halflorentz needs W > 0 and cutoff > 0");
            D[i] = d.W * std::tan(r.uniform() * std::atan(d.cutoff / d.W));
        } else if (d.dist == "gauss") {
            const double u1 = r.uniform_pos(), u2 = r.uniform();
            D[i] = d.mean + d.sigma * std::sqrt(-2 * std::log(u1)) * std::cos(2 * M_PI * u2);
        } else if (d.dist == "box") {
            D[i] = d.lo + (d.hi - d.lo) * r.uniform();
        } else if (d.dist == "delta") {
            D[i] = d.value;
        } else throw std::invalid_argument("unknown disorder distribution '" + d.dist + "' (halflorentz gauss box delta)");
    }
    return D;
}

std::array<double, 3> pyrochlore_local_z(int sub) {
    static const double Z[4][3] = {{1, 1, 1}, {1, -1, -1}, {-1, 1, -1}, {-1, -1, 1}};
    const double s = 1 / std::sqrt(3.0);
    return {Z[sub][0] * s, Z[sub][1] * s, Z[sub][2] * s};
}

static std::array<double, 3> unit(std::array<double, 3> f) {
    const double l = std::sqrt(f[0] * f[0] + f[1] * f[1] + f[2] * f[2]);
    if (!(l > 0)) return {0, 0, 0};
    return {f[0] / l, f[1] / l, f[2] / l};
}

std::vector<Bond> pyrochlore_further_bonds(const Cluster& c, const std::string& kind) {
    if (!c.is_pyrochlore()) throw std::invalid_argument("pyrochlore_further_bonds needs a pyrochlore cluster");
    if (kind == "J2") return c.bonds(2);
    if (kind != "J3a" && kind != "J3b") throw std::invalid_argument("further-neighbour bonds: J2, J3a or J3b, not '" + kind + "'");
    std::vector<std::vector<Vec3>> nn(4);              // nearest-neighbour displacements of each sublattice
    for (const Bond& b : c.bonds(1)) {
        nn[c.sub[b.i]].push_back(b.d);
        nn[c.sub[b.j]].push_back({-b.d[0], -b.d[1], -b.d[2]});
    }
    const bool chain = kind == "J3a";
    std::vector<Bond> out;
    for (const Bond& b : c.bonds(3)) {
        bool mid = false;                                // r_i + d/2 is a site: i, mid, j on one straight chain
        for (const Vec3& e : nn[c.sub[b.i]])
            mid = mid || std::abs(e[0] - b.d[0] / 2) + std::abs(e[1] - b.d[1] / 2) + std::abs(e[2] - b.d[2] / 2) < 1e-6;
        if (mid == chain) out.push_back(b);
    }
    return out;
}

static const char* const kFurther[3] = {"J2", "J3a", "J3b"};

Model pyrochlore_rtfim(const Cluster& c, double Jzz, double h, std::array<double, 3> field, const std::vector<double>& delta,
                       double J2, double J3a, double J3b) {
    if (!c.is_pyrochlore()) throw std::invalid_argument("pyrochlore_rtfim needs a pyrochlore cluster");
    if ((int)delta.size() != c.n) throw std::invalid_argument("pyrochlore_rtfim: one Delta per site");
    const auto nh = unit(field);
    std::vector<std::vector<int>> b;
    for (const auto& t : c.tets)
        for (int x = 0; x < 4; ++x)
            for (int y = x + 1; y < 4; ++y) b.push_back({std::min(t[x], t[y]), std::max(t[x], t[y])});
    Model m(c.n);
    m.add("zz", b, std::vector<double>(b.size(), Jzz));
    const double Jf[3] = {J2, J3a, J3b};
    for (int k = 0; k < 3; ++k) {
        if (Jf[k] == 0) continue;
        std::vector<std::vector<int>> fb;
        for (const Bond& x : pyrochlore_further_bonds(c, kFurther[k])) fb.push_back({x.i, x.j});
        m.add("zz", fb, std::vector<double>(fb.size(), Jf[k]));
    }
    std::vector<std::vector<int>> s;
    std::vector<double> hz, hx;
    for (int i = 0; i < c.n; ++i) {
        const auto z = pyrochlore_local_z(c.sub[i]);
        s.push_back({i});
        hz.push_back(-h * (nh[0] * z[0] + nh[1] * z[1] + nh[2] * z[2]));
        hx.push_back(delta[i] / 2);
    }
    if (h != 0) m.add("hz", s, hz);
    m.add("hx", s, hx);
    bool neg = false;                                   // the sign of Delta_i is a gauge choice (rotation by pi about z)
    for (double d : delta) neg = neg || d < 0;
    if (neg) for (double d : delta) m.gauge.push_back(d < 0 ? -1 : 1);
    return m;
}

IsingMeasure pyrochlore_rtfim_measure(const Cluster& c, std::array<double, 3> field, double J2, double J3a, double J3b) {
    IsingMeasure ms;
    const auto nh = unit(field);
    for (int i = 0; i < c.n; ++i) {
        const auto z = pyrochlore_local_z(c.sub[i]);
        ms.mw.push_back(nh[0] * z[0] + nh[1] * z[1] + nh[2] * z[2]);
        ms.group.push_back(c.sub[i]);
    }
    ms.mnorm = c.n / 4.0;
    ms.group_names = {"0", "1", "2", "3"};
    for (const auto& t : c.tets)
        for (int x = 0; x < 4; ++x)
            for (int y = x + 1; y < 4; ++y) ms.zzclass.push_back((c.sub[t[x]] == 0 || c.sub[t[y]] == 0) ? 0 : 1);
    ms.class_names = {"apex", "kag"};
    const double Jf[3] = {J2, J3a, J3b};
    for (int k = 0; k < 3; ++k) {                       // same order and bonds as pyrochlore_rtfim's further terms
        if (Jf[k] == 0) continue;
        ms.zzclass.insert(ms.zzclass.end(), pyrochlore_further_bonds(c, kFurther[k]).size(), (int)ms.class_names.size());
        ms.class_names.push_back(kFurther[k]);
    }
    ms.cnorm = c.n / 2.0;
    return ms;
}

}  // namespace qmc
