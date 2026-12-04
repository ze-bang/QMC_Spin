// Continuous-time worm QMC: see qmc/worm.hpp. Per-bond J and t, per-site mu and lam; RNG xoshiro256++ with unbiased
// bounded integers; the hexagon table comes from the lattice layer's loops.
#include "qmc/worm.hpp"

#include <algorithm>
#include <cmath>
#include <map>
#include <sstream>
#include <stdexcept>

namespace qmc {

namespace {

inline double logint(double r, double L) {   // log int_0^L exp(-r y) dy
    const double z = r * L;
    if (std::fabs(z) < 1e-10) return std::log(L) - 0.5 * z;
    if (r > 0) return std::log(-std::expm1(-z)) - std::log(r);
    return -z + std::log(-std::expm1(z)) - std::log(-r);
}

inline double logsumexp(const std::vector<double>& v) {
    double m = -INFINITY;
    for (double x : v) m = std::max(m, x);
    if (!std::isfinite(m)) return m;
    double s = 0.0;
    for (double x : v) s += std::exp(x - m);
    return m + std::log(s);
}

}  // namespace

// ---------------------------------------------------------------------------------------------------------- spec
WormSpec worm_spec_plain(int n) {
    WormSpec s;
    s.group.assign(n, 0);
    s.group_names = {"all"};
    return s;
}

WormSpec worm_spec(const Cluster& c, bool hexagons) {
    WormSpec s;
    s.group = c.sub;
    const int nb = (int)c.uc.basis.size();
    for (int b = 0; b < nb; ++b) s.group_names.push_back(std::to_string(b));
    s.pyrochlore = c.is_pyrochlore() && nb == 4;
    if (!c.is_pyrochlore()) return s;
    s.ordered.resize(c.n);
    for (int i = 0; i < c.n; ++i) s.ordered[i] = c.sub[i] < 2 ? 1 : -1;   // the ordered ice state (= IceSampler::set_ordered)
    if (!hexagons) return s;
    // all 6-site cycles of the tetrahedron graph (contractible or winding, found by a closed-walk search), kept
    // if their 6 tetrahedra and 6 + 12 sites are distinct
    for (const Loop& L : c.loops(6)) {
        if (L.sites.size() != 6) continue;
        WormHex h;
        bool ok = true;
        std::vector<int> used(L.sites.begin(), L.sites.end()), tl;
        for (int i = 0; i < 6 && ok; ++i) {
            h.s[i] = L.sites[i];
            const int a = L.sites[i], b = L.sites[(i + 1) % 6];
            int t = -1, nt = 0;
            for (int ta : c.site_tets[a])
                for (int tb : c.site_tets[b])
                    if (ta == tb) { t = ta; ++nt; }
            if (nt != 1) { ok = false; break; }
            tl.push_back(t);
            int no = 0;
            for (int y : c.tets[t]) {
                if (y == a || y == b) continue;
                if (no < 2) h.out[i][no] = y;
                ++no;
            }
            if (no != 2) { ok = false; break; }
            used.push_back(h.out[i][0]);
            used.push_back(h.out[i][1]);
        }
        if (ok) {
            std::sort(used.begin(), used.end());
            std::sort(tl.begin(), tl.end());
            ok = std::unique(used.begin(), used.end()) == used.end() && std::unique(tl.begin(), tl.end()) == tl.end();
        }
        if (ok) s.hexes.push_back(h); else ++s.hex_rejected;
    }
    return s;
}

// -------------------------------------------------------------------------------------------------------- tables
WormTables::WormTables(const Model& m, const WormSpec& sp) : N(m.n), spec(sp), model_hash(m.hash()) {
    if ((int)spec.group.size() != N) throw std::invalid_argument("worm: spec.group must have one entry per site");
    ngroup = 1 + *std::max_element(spec.group.begin(), spec.group.end());
    if ((int)spec.group_names.size() < ngroup) throw std::invalid_argument("worm: a name per group");
    if (spec.pyrochlore && ngroup != 4) throw std::invalid_argument("worm: pyrochlore G needs 4 sublattice groups");
    if (!spec.mw.empty() && ((int)spec.mw.size() != N || !(spec.mnorm > 0) || spec.nmeas < 1))
        throw std::invalid_argument("worm: spec.mw needs one weight per site, mnorm > 0 and nmeas >= 1");
    gauge.assign(N, 1);
    for (int i = 0; i < N; ++i) gauge[i] = m.g(i);
    std::map<std::pair<int, int>, double> J, t;
    std::vector<double> h(N, 0.0), lm(N, 0.0);
    for (const Term& T : m.terms) {
        for (size_t o = 0; o < T.sites.size(); ++o) {
            const auto& s = T.sites[o];
            if (T.kind == "zz" || T.kind == "hop") {
                if (s[0] == s[1]) throw std::invalid_argument("worm: self-bond");
                auto& dst = T.kind == "zz" ? J : t;
                dst[{std::min(s[0], s[1]), std::max(s[0], s[1])}] += T.amp[o];
            } else if (T.kind == "hz") h[s[0]] += T.amp[o];
            else if (T.kind == "hx") lm[s[0]] += T.amp[o];
            else throw std::invalid_argument("worm: '" + T.kind + "' terms are not supported (zz, hz, hop, hx only)");
        }
    }
    e_const = m.constant;
    mu.assign(N, 0.0);
    std::vector<std::vector<std::pair<int, double>>> za(N), ha(N);
    double jsum = 0;
    int jn = 0;
    escale = 0;
    for (auto& [p, v] : J) {
        if (v == 0) continue;
        za[p.first].push_back({p.second, v});
        za[p.second].push_back({p.first, v});
        mu[p.first] += v / 2;
        mu[p.second] += v / 2;
        e_const += v / 4;
        jsum += v; ++jn;
        escale = std::max(escale, std::abs(v));
    }
    hex_t = -1;
    for (auto& [p, v] : t) {
        if (v == 0) continue;
        const double tg = v * gauge[p.first] * gauge[p.second];
        if (tg < 0)
            throw std::invalid_argument("worm: sign problem: hop (" + std::to_string(p.first) + "," + std::to_string(p.second) +
                                        ") has a positive off-diagonal element after the gauge");
        ha[p.first].push_back({p.second, tg});
        ha[p.second].push_back({p.first, tg});
        escale = std::max(escale, tg);
        if (hex_t < 0) hex_t = tg;
        else if (std::abs(tg - hex_t) > 1e-12 * hex_t) hex_t = 0;
    }
    if (hex_t < 0) hex_t = 0;
    for (auto& v : ha) has_hop = has_hop || !v.empty();
    lam.assign(N, 0.0);
    for (int i = 0; i < N; ++i) {
        mu[i] -= h[i];
        e_const -= h[i] / 2;
        lam[i] = lm[i] * gauge[i];
        if (lam[i] < 0) throw std::invalid_argument("worm: sign problem: hx on site " + std::to_string(i) + " is positive after the gauge");
        if (lam[i] > 0) has_field = true;
        escale = std::max(escale, lam[i]);
    }
    if (!(escale > 0)) escale = 1;
    hex_kappa = jn ? jsum / jn : 1.0;
    if (!(hex_kappa > 0)) hex_kappa = 1.0;
    zoff.assign(N + 1, 0);
    hoff.assign(N + 1, 0);
    for (int i = 0; i < N; ++i) {
        std::sort(za[i].begin(), za[i].end());
        std::sort(ha[i].begin(), ha[i].end());
        zoff[i + 1] = zoff[i] + (int)za[i].size();
        hoff[i + 1] = hoff[i] + (int)ha[i].size();
        for (auto& [k, v] : za[i]) { znb.push_back(k); zJ.push_back(v); }
        for (auto& [k, v] : ha[i]) { hnb.push_back(k); ht.push_back(v); }
    }
    group_size.assign(ngroup, 0);
    for (int g : spec.group) group_size[g]++;
    // hexagon moves need the hop amplitude t on every edge of a hexagon and on every pair of a hexagon site with its
    // outside sites (outside pairs move between those): checked here, refused at run time if not
    if (!spec.hexes.empty() && hex_t > 0)
        for (const WormHex& x : spec.hexes)
            for (int i = 0; i < 6; ++i) {
                bool ok = t_of(x.s[i], x.s[(i + 1) % 6]) == hex_t;
                for (int o : x.out[i]) ok = ok && t_of(x.s[i], o) == hex_t && t_of(x.s[(i + 1) % 6], o) == hex_t;
                if (!ok) hex_t = 0;
            }
}

double WormTables::t_of(int i, int j) const {
    for (int k = hoff[i]; k < hoff[i + 1]; ++k)
        if (hnb[k] == j) return ht[k];
    return 0.0;
}

std::vector<std::string> WormTables::obs_names() const {
    // per sweep: Z = fraction of steps in the Z sector; eZ, e2Z, kZ, xZ = sums over the Z-sector steps (divided by the
    // steps) of E/N, (E/N)^2, n_events/N and X/N; gZ<a>_<b> = (G-sector steps with the b+ end in a and the b end in b,
    // gauge-signed) / (2 eta beta N steps); M, M2 = S^z_tot / N and S^z_tot^2 / N at tau = 0; q0 = overlap with the start
    std::vector<std::string> o = {"Z", "eZ", "e2Z", "kZ", "xZ", "M", "M2", "q0"};
    for (int a = 0; a < ngroup; ++a)
        for (int b = 0; b < ngroup; ++b) o.push_back("gZ" + spec.group_names[a] + "_" + spec.group_names[b]);
    // with a projected magnetization (spec.mw): per sweep, over its nmeas measurement points (divided by nmeas): Zm =
    // fraction in the Z sector; MnZ, Mn2Z, EmZ, MnEZ = sums over those in Z of Mbar, Mbar^2, E/N, Mbar E/N; Sz<g>Z =
    // sum of the time-averaged S^z per site of group g
    if (!spec.mw.empty()) {
        for (const char* x : {"Zm", "MnZ", "Mn2Z", "EmZ", "MnEZ"}) o.push_back(x);
        for (int a = 0; a < ngroup; ++a) o.push_back("Sz" + spec.group_names[a] + "Z");
    }
    return o;
}

std::string WormTables::summary() const {
    std::ostringstream s;
    int nz = 0, nh = 0, nl = 0;
    for (int i = 0; i < N; ++i) { nz += zoff[i + 1] - zoff[i]; nh += hoff[i + 1] - hoff[i]; nl += lam[i] > 0; }
    s << "# worm: N=" << N << " zz pairs=" << nz / 2 << " hop pairs=" << nh / 2 << " field sites=" << nl
      << " E_c/N=" << e_const / N << " groups=" << ngroup << " hexagons=" << spec.hexes.size() << " (rejected "
      << spec.hex_rejected << ") hex_t=" << hex_t << " model=" << model_hash;
    return s.str();
}

// ---------------------------------------------------------------------------------------------------- the worm
Worm::Worm(const WormTables& t, double b) : T(&t), N(t.N), beta(b) {
    for (int i = 0; i < N; ++i)
        if (t.lam[i] > 0) fsites_.push_back(i);
    set_probabilities();
    std::vector<uint8_t> occ(N, 0);
    init(occ);
}

void Worm::set_probabilities() {
    p_shift = p_jump = p_rem = 0.25;
    if (T->has_field) { p_close = 0.10; p_park = 0.10; p_unpark = 0.5; }   // swap keeps 0.05
    else { p_close = 0.15; p_park = 0.0; p_unpark = 0.0; }                // swap 0.10
}

void Worm::reset_stats() {
    for (int k = 0; k < 8; ++k) att[k] = acc[k] = 0;
    for (int k = 0; k < 3; ++k) hatt[k] = hacc[k] = hblk[k] = 0;
    latt = lacc = lblk = 0;
    for (int k = 0; k < 3; ++k) fatt[k] = facc[k] = 0;
}

void Worm::init(const std::vector<uint8_t>& o) {
    if ((int)o.size() != N) throw std::invalid_argument("worm init: one occupation per site");
    first.assign(N, -1);
    cnt.assign(N, 0);
    nempty = o;
    init_occ = o;
    nd.clear(); freel.clear(); fidx.clear(); flist.clear();
    fl[0].clear(); fl[1].clear();
    nk = 0; inG = false; head = tail = -1; xsum = 0.0;
    S = compute_S();
    hex_setup();
}

double Worm::wrapT(double x) const {
    x = std::fmod(x, beta);
    if (x < 0) x += beta;
    if (x >= beta) x -= beta;
    return x;
}

int Worm::newnode() {
    if (!freel.empty()) { const int i = freel.back(); freel.pop_back(); return i; }
    nd.push_back(Node());
    fidx.push_back(-1);
    flist.push_back(-1);
    return (int)nd.size() - 1;
}

void Worm::field_add(int x) {
    const int t = ftype(x);
    fidx[x] = (int)fl[t].size(); flist[x] = t; fl[t].push_back(x);
    xsum += 1.0 / T->lam[nd[x].site];
}
void Worm::field_del(int x) {
    const int t = flist[x], i = fidx[x], last = fl[t].back();
    fl[t][i] = last; fidx[last] = i; fl[t].pop_back();
    fidx[x] = -1; flist[x] = -1;
    xsum -= 1.0 / T->lam[nd[x].site];
}

// node with the largest time <= tau (strict: < tau), cyclically; requires cnt[s] >= 1
int Worm::find_pred(int s, double tau, bool strict) const {
    const int f = first[s];
    if (strict ? !(nd[f].t < tau) : !(nd[f].t <= tau)) return nd[f].prev;
    int p = f;
    while (true) {
        const int q = nd[p].next;
        if (q == f) break;
        if (strict ? !(nd[q].t < tau) : !(nd[q].t <= tau)) break;
        p = q;
    }
    return p;
}

void Worm::list_insert(int x) {
    const int s = nd[x].site;
    if (cnt[s] == 0) {
        nd[x].prev = nd[x].next = x;
        first[s] = x;
        cnt[s] = 1;
        return;
    }
    const int f = first[s];
    int p;
    if (nd[x].t < nd[f].t) { p = nd[f].prev; first[s] = x; }
    else p = find_pred(s, nd[x].t, false);
    const int q = nd[p].next;
    nd[x].prev = p; nd[x].next = q;
    nd[p].next = x; nd[q].prev = x;
    cnt[s] += 1;
}
void Worm::list_remove(int x) {
    const int s = nd[x].site;
    if (cnt[s] == 1) { first[s] = -1; cnt[s] = 0; return; }
    const int p = nd[x].prev, q = nd[x].next;
    nd[p].next = q; nd[q].prev = p;
    if (first[s] == x) first[s] = q;
    cnt[s] -= 1;
}
void Worm::move_time(int x, double newt) {   // cyclic order preserved
    nd[x].t = newt;
    const int s = nd[x].site;
    if (cnt[s] < 2) return;
    if (nd[x].t < nd[nd[x].prev].t) first[s] = x;
    else if (nd[nd[x].next].t < nd[x].t) first[s] = nd[x].next;
}

// ---------------------------------------------------------------------------------------------------- heat bath
// Flip the occupation of site s on a segment that starts at tau0 and extends a distance x in direction dir; sg = +1 if
// the segment becomes occupied, -1 if emptied. log w(x) = -sg int u_s, u_s = sum_{k zz-nbr of s} J_sk n_k - mu_s.
void Worm::build_hb(int s, double tau0, int dir, double Lmax, int sg) {
    bp_.clear();
    double Usum = 0.0;
    for (int kk = T->zoff[s]; kk < T->zoff[s + 1]; ++kk) {
        const int k = T->znb[kk];
        const double J = T->zJ[kk];
        if (cnt[k] == 0) { Usum += J * nempty[k]; continue; }
        if (dir > 0) {
            const int p = find_pred(k, tau0, false);
            Usum += J * nd[p].nafter;
            int q = nd[p].next;
            for (int c = 0; c < cnt[k]; ++c) {
                double d = nd[q].t - tau0;
                if (d <= 0) d += beta;
                if (d >= Lmax) break;
                bp_.push_back({d, J * (nd[q].nafter - nd[nd[q].prev].nafter)});
                q = nd[q].next;
            }
        } else {
            const int p = find_pred(k, tau0, true);
            Usum += J * nd[p].nafter;
            int q = p;
            for (int c = 0; c < cnt[k]; ++c) {
                double d = tau0 - nd[q].t;
                if (d <= 0) d += beta;
                if (d >= Lmax) break;
                bp_.push_back({d, J * (nd[nd[q].prev].nafter - nd[q].nafter)});
                q = nd[q].prev;
            }
        }
    }
    std::sort(bp_.begin(), bp_.end(), [](const BP& u, const BP& v) { return u.d < v.d; });
    hb_.start.clear(); hb_.len.clear(); hb_.rate.clear(); hb_.a.clear(); hb_.logI.clear();
    double cur = 0.0, acur = 0.0, Ucur = Usum;
    const double mus = T->mu[s];
    auto push = [&](double l) {
        const double r = sg * (Ucur - mus);
        hb_.start.push_back(cur); hb_.len.push_back(l); hb_.rate.push_back(r); hb_.a.push_back(acur);
        hb_.logI.push_back(acur + logint(r, l));
        acur -= r * l;
    };
    for (const BP& b : bp_) {
        if (b.d > cur) { push(b.d - cur); cur = b.d; }
        Ucur += b.dU;
    }
    if (Lmax > cur) push(Lmax - cur);
    hb_.logOmega = logsumexp(hb_.logI);
}

double Worm::hb_logw(double x) const {
    int m = 0;
    const int np = (int)hb_.len.size();
    while (m + 1 < np && hb_.start[m + 1] <= x) ++m;
    return hb_.a[m] - hb_.rate[m] * (x - hb_.start[m]);
}

double Worm::hb_sample(Rng& r, double& logw) {
    const int np = (int)hb_.len.size();
    const double v = r.uniform_pos();
    double accp = 0.0;
    int m = np - 1;
    for (int i = 0; i < np; ++i) {
        accp += std::exp(hb_.logI[i] - hb_.logOmega);
        if (v < accp) { m = i; break; }
    }
    const double rt = hb_.rate[m], Lm = hb_.len[m], z = rt * Lm, u = r.uniform_pos();
    double y;
    if (std::fabs(z) < 1e-10) y = u * Lm;
    else if (rt > 0) y = -std::log1p(-u * (-std::expm1(-z))) / rt;
    else { const double aa = -rt; y = Lm + std::log(u + (1.0 - u) * std::exp(-aa * Lm)) / aa; }
    const double tiny = 1e-12 * Lm;
    if (y < tiny) y = tiny;
    if (y > Lm - tiny) y = Lm - tiny;
    logw = hb_.a[m] - rt * y;
    return hb_.start[m] + y;
}

// bounding distance from tau0 on site s in direction dir (beta if the site has no events)
double Worm::bound_dist(int s, double tau0, int dir) const {
    if (cnt[s] == 0) return beta;
    if (dir > 0) { const int p = find_pred(s, tau0, false); return distUp(tau0, nd[nd[p].next].t); }
    const int q = find_pred(s, tau0, true);
    return distUp(nd[q].t, tau0);
}

// -------------------------------------------------------------------------------------------------------- moves
void Worm::create(Rng& r) {
    att[0]++;
    const int s = (int)r.below(N);
    const double tau0 = r.uniform() * beta;
    const int d = rdir(r);
    const int n = occ(s, tau0);
    const int sg = (n == 0) ? 1 : -1;
    const double Lmax = bound_dist(s, tau0, d);
    build_hb(s, tau0, d, Lmax, sg);
    const double logA = std::log(eta * N * beta * p_close / (1.0 - p_unpark)) + hb_.logOmega;
    if (std::log(r.uniform_pos()) >= logA) return;
    double logw;
    const double x = hb_sample(r, logw);
    const int tl = newnode(), hd = newnode();
    nd[tl] = Node{tau0, s, WORM, -1, -1, -1, 0};
    nd[hd] = Node{wrapT(tau0 + d * x), s, WORM, -1, -1, -1, 0};
    if (d > 0) { nd[tl].nafter = 1 - n; nd[hd].nafter = n; }
    else { nd[hd].nafter = 1 - n; nd[tl].nafter = n; }
    list_insert(tl);
    list_insert(hd);
    head = hd; tail = tl; inG = true;
    S -= logw;
    acc[0]++;
}

void Worm::close(Rng& r) {
    att[1]++;
    const int s = nd[head].site;
    if (nd[tail].site != s) return;
    const int d2 = rdir(r);
    const int e = d2 > 0 ? nd[head].next : nd[head].prev;
    if (e != tail) return;
    const int d = -d2;   // direction from tail to head
    const int b = d > 0 ? nd[head].next : nd[head].prev;
    const double Lmax = (b == tail) ? beta : distDir(nd[tail].t, nd[b].t, d);
    const double x = distDir(nd[tail].t, nd[head].t, d);
    const int n = (d > 0) ? nd[nd[tail].prev].nafter : nd[tail].nafter;   // outside the worm segment
    const int sg = (n == 0) ? 1 : -1;
    build_hb(s, nd[tail].t, d, Lmax, sg);
    const double logw = hb_logw(x);
    const double logA = -(std::log(eta * N * beta * p_close / (1.0 - p_unpark)) + hb_.logOmega);
    if (std::log(r.uniform_pos()) >= logA) return;
    list_remove(head);
    list_remove(tail);
    if (cnt[s] == 0) nempty[s] = (uint8_t)n;
    freenode(head); freenode(tail);
    head = tail = -1; inG = false;
    S += logw;
    acc[1]++;
}

void Worm::shift(Rng& r) {
    att[2]++;
    const int s = nd[head].site;
    const int P = nd[head].prev, Nx = nd[head].next;
    const double Lmax = (P == Nx) ? beta : distUp(nd[P].t, nd[Nx].t);
    const int nlo = nd[P].nafter, nhi = nd[head].nafter;
    const int sg = nlo - nhi;
    build_hb(s, nd[P].t, +1, Lmax, sg);
    const double xold = distUp(nd[P].t, nd[head].t);
    const double lwold = hb_logw(xold);
    double lwnew;
    const double xnew = hb_sample(r, lwnew);
    S -= (lwnew - lwold);
    move_time(head, wrapT(nd[P].t + xnew));
    acc[2]++;
}

void Worm::jump(Rng& r) {
    att[3]++;
    const int i = nd[head].site;
    const int z = T->hoff[i + 1] - T->hoff[i];
    if (z == 0) return;
    const double tH = nd[head].t;
    const int nlo = nd[nd[head].prev].nafter;
    const bool isb = (nlo == 1);   // b (annihilator) head: occupied below
    const int kk = T->hoff[i] + (int)r.below(z);
    const int j = T->hnb[kk];
    const double tij = T->ht[kk];
    const int nj = occ(j, tH);
    const int d = (isb == (nj == 0)) ? 1 : -1;
    const int sg = (nj == 0) ? 1 : -1;
    const double Lmax = bound_dist(j, tH, d);
    build_hb(j, tH, d, Lmax, sg);
    const double logA = std::log(tij * z * p_rem / (2.0 * p_jump)) + hb_.logOmega;
    if (std::log(r.uniform_pos()) >= logA) return;
    double logw;
    const double x = hb_sample(r, logw);
    const int ki = head;   // the head node on i becomes the kink end on i (same time, same nafter)
    const int kj = newnode(), hd = newnode();
    nd[kj] = Node{tH, j, KINK, ki, -1, -1, 0};
    nd[hd] = Node{wrapT(tH + d * x), j, WORM, -1, -1, -1, 0};
    if (d > 0) { nd[kj].nafter = 1 - nj; nd[hd].nafter = nj; }
    else { nd[hd].nafter = 1 - nj; nd[kj].nafter = nj; }
    nd[ki].type = KINK; nd[ki].partner = kj;
    list_insert(kj);
    list_insert(hd);
    head = hd;
    nk += 1;
    S -= logw;
    acc[3]++;
}

void Worm::unjump(Rng& r) {
    att[4]++;
    const int j = nd[head].site;
    const int d2 = rdir(r);
    const int e = d2 > 0 ? nd[head].next : nd[head].prev;
    if (nd[e].type != KINK) return;
    const int ki = nd[e].partner;
    const int i = nd[ki].site;
    const double tk = nd[e].t;
    const int d = -d2;   // direction from kink to head
    const int b = d > 0 ? nd[head].next : nd[head].prev;
    const double Lmax = (b == e) ? beta : distDir(tk, nd[b].t, d);
    const double x = distDir(tk, nd[head].t, d);
    const int nseg = (d > 0) ? nd[e].nafter : nd[head].nafter;
    const int nj = 1 - nseg;
    const int sg = (nj == 0) ? 1 : -1;
    build_hb(j, tk, d, Lmax, sg);
    const double logw = hb_logw(x);
    const double tij = T->t_of(i, j);
    const int z = T->hoff[i + 1] - T->hoff[i];
    const double logA = -(std::log(tij * z * p_rem / (2.0 * p_jump)) + hb_.logOmega);
    if (std::log(r.uniform_pos()) >= logA) return;
    const int oldh = head;
    list_remove(e);
    list_remove(oldh);
    if (cnt[j] == 0) nempty[j] = (uint8_t)nj;
    freenode(e); freenode(oldh);
    nd[ki].type = WORM; nd[ki].partner = -1;
    head = ki;
    nk -= 1;
    S += logw;
    acc[4]++;
}

// Z -> G: a random field node u and a random field node v of the opposite type become head and tail
void Worm::unpark(Rng& r) {
    att[6]++;
    const int nF = nfield();
    if (nF < 2) return;
    const int k = (int)r.below(nF);
    const int u = (k < (int)fl[0].size()) ? fl[0][k] : fl[1][k - fl[0].size()];
    const std::vector<int>& opp = fl[1 - flist[u]];
    if (opp.empty()) return;
    const int v = opp[r.below(opp.size())];
    const double lu = T->lam[nd[u].site], lv = T->lam[nd[v].site];
    const double logA = std::log(eta / (lu * lv) * p_park * (double)nF * (double)nF / (2.0 * p_unpark));
    if (std::log(r.uniform_pos()) >= logA) return;
    field_del(u); field_del(v);
    nd[u].type = WORM; nd[v].type = WORM;
    head = u; tail = v; inG = true;
    acc[6]++;
}

// G -> Z: the worm ends become two field nodes (world lines unchanged)
void Worm::park(Rng& r) {
    att[7]++;
    const int nF = nfield() + 2;
    const double lh = T->lam[nd[head].site], lt = T->lam[nd[tail].site];
    const double logA = std::log(lh * lt / eta * 2.0 * p_unpark / (p_park * (double)nF * (double)nF));
    if (std::log(r.uniform_pos()) >= logA) return;
    nd[head].type = FIELD; nd[tail].type = FIELD;
    field_add(head); field_add(tail);
    head = tail = -1; inG = false;
    acc[7]++;
}

void Worm::step(Rng& r) {
    if (!inG) {
        if (p_unpark > 0 && r.uniform() < p_unpark) unpark(r);
        else create(r);
        return;
    }
    const double x = r.uniform();
    if (x < p_shift) shift(r);
    else if (x < p_shift + p_jump) jump(r);
    else if (x < p_shift + p_jump + p_rem) unjump(r);
    else if (x < p_shift + p_jump + p_rem + p_close) close(r);
    else if (x < p_shift + p_jump + p_rem + p_close + p_park) park(r);
    else { att[5]++; acc[5]++; std::swap(head, tail); }
}

void Worm::run(Rng& r, int64_t steps, WormAcc* a) {
    const bool hex = hex_rate > 0 && !T->spec.hexes.empty();
    if (hex_rate > 0 && !(T->hex_t > 0)) throw std::runtime_error("hexagon moves need a uniform hop amplitude on every hexagon bond");
    const bool lf = lineflip_rate > 0;
    const bool fm = fieldmove_rate > 0 && !fsites_.empty();
    const int fm_whole = fm ? (int)std::floor(fieldmove_rate) : 0;
    const double fm_frac = fm ? fieldmove_rate - fm_whole : 0.0;
    const int ng = T->ngroup;
    const double invN = 1.0 / N;
    // projected-magnetization points: the steps s where floor((s + 1) K / steps) increases (K points, the last at s =
    // steps - 1)
    const int64_t K = T->spec.mw.empty() ? 0 : std::min<int64_t>(std::max(1, T->spec.nmeas), steps);
    for (int64_t s = 0; s < steps; ++s) {
        step(r);
        if (hex && !inG && r.uniform() < hex_rate) hex_move(r);
        if (lf && !inG && r.uniform() < lineflip_rate) line_flip(r);
        if (fm && !inG) {
            for (int k = 0; k < fm_whole; ++k) field_move(r);
            if (fm_frac > 0 && r.uniform() < fm_frac) field_move(r);
        }
        if (!a) continue;
        if (K && !inG && (s + 1) * K / steps != s * K / steps) measure_m(a);
        if (!inG) {
            const double noff = (double)n_events();
            const double e = ((S - noff) / beta + T->e_const) * invN;
            a->nZ += 1; a->sE += e; a->sE2 += e * e; a->sK += noff * invN; a->sX += xsum / beta * invN;
        } else {
            a->nG += 1;
            const int bd = (nd[nd[head].prev].nafter == 0) ? head : tail;   // b+ end: empty below
            const int bb = (bd == head) ? tail : head;
            const int si = nd[bd].site, sj = nd[bb].site;
            a->cG[T->spec.group[si] * ng + T->spec.group[sj]] += T->gauge[si] * T->gauge[sj];
        }
    }
}

void Worm::sample(const WormAcc& A, int64_t steps, std::vector<double>& v) const {
    const int ng = T->ngroup;
    const bool pm = !T->spec.mw.empty();
    v.assign(8 + ng * ng + (pm ? 5 + ng : 0), 0.0);
    const double inv = 1.0 / double(steps);
    v[0] = A.nZ * inv; v[1] = A.sE * inv; v[2] = A.sE2 * inv; v[3] = A.sK * inv; v[4] = A.sX * inv;
    const auto mq = tau0_stats();
    v[5] = mq.first / N; v[6] = mq.first * mq.first / N; v[7] = mq.second;
    for (int g = 0; g < ng * ng; ++g) v[8 + g] = A.cG[g] / (2.0 * eta * beta * N) * inv;
    if (pm) {
        const double im = 1.0 / double(std::min<int64_t>(std::max(1, T->spec.nmeas), steps));
        double* w = &v[8 + ng * ng];
        w[0] = A.mZ * im; w[1] = A.mM * im; w[2] = A.mM2 * im; w[3] = A.mE * im; w[4] = A.mME * im;
        for (int g = 0; g < ng; ++g) w[5 + g] = A.mSz[g] * im;
    }
}

void Worm::sbar(std::vector<double>& out) const {
    out.resize(N);
    for (int s = 0; s < N; ++s) {
        if (cnt[s] == 0) { out[s] = nempty[s] - 0.5; continue; }
        // segments [t_q, t_next(q)) carry nafter_q; the last one wraps to the first event (first[s] is the earliest)
        const int f = first[s];
        int q = f;
        double I = 0.0;
        for (int c = 0; c < cnt[s]; ++c) {
            const int nx = nd[q].next;
            const double tn = (c + 1 < cnt[s]) ? nd[nx].t : beta + nd[f].t;
            I += nd[q].nafter * (tn - nd[q].t);
            q = nx;
        }
        out[s] = I / beta - 0.5;
    }
}

void Worm::measure_m(WormAcc* a) {
    const WormSpec& sp = T->spec;
    sbar(sbar_);
    double M = 0.0;
    for (int s = 0; s < N; ++s) {
        M += sp.mw[s] * sbar_[s];
        a->mSz[sp.group[s]] += sbar_[s] / T->group_size[sp.group[s]];
    }
    M /= sp.mnorm;
    const double e = energy() / N;
    a->mZ += 1; a->mM += M; a->mM2 += M * M; a->mE += e; a->mME += M * e;
}

// ------------------------------------------------------------------------------------------- world-line flips
void Worm::flip_line(int s) {
    if (cnt[s] == 0) { nempty[s] ^= 1; return; }
    int q = first[s];
    for (int c = 0; c < cnt[s]; ++c, q = nd[q].next) nd[q].nafter ^= 1;
}

void Worm::line_flip(Rng& r) {
    const int s = (int)r.below(N);
    latt++;
    if (cnt[s] > 0) {                          // only field nodes may sit on the line (a kink ties it to a partner)
        int q = first[s];
        for (int c = 0; c < cnt[s]; ++c, q = nd[q].next)
            if (nd[q].type != FIELD) { lblk++; return; }
    }
    lf_site_[0] = s;
    const double S0 = local_action(lf_site_);
    flip_line(s);
    const double dS = local_action(lf_site_) - S0;
    if (dS <= 0 || r.uniform() < std::exp(-dS)) {
        if (cnt[s] > 0) {                      // raising <-> lowering (same site: X unchanged)
            int q = first[s];
            for (int c = 0; c < cnt[s]; ++c, q = nd[q].next) field_retype(q);
        }
        S += dS;
        lacc++;
    } else {
        flip_line(s);
    }
}

// ------------------------------------------------------------------------------------------- field-node moves
void Worm::field_move(Rng& r) {
    const double x = r.uniform();
    if (x < 1.0 / 3.0) field_insert(r);
    else if (x < 2.0 / 3.0) field_remove(r);
    else field_shift(r);
}

// two field nodes on a random field site flip a heat-bath segment (as create, with both ends parked at once)
void Worm::field_insert(Rng& r) {
    fatt[0]++;
    const int nfs = (int)fsites_.size();
    const int s = fsites_[r.below(nfs)];
    const double tau0 = r.uniform() * beta;
    const int d = rdir(r);
    const int n = occ(s, tau0);
    const int sg = (n == 0) ? 1 : -1;
    const double Lmax = bound_dist(s, tau0, d);
    build_hb(s, tau0, d, Lmax, sg);
    const double logA = 2.0 * std::log(T->lam[s]) + std::log((double)nfs * beta) + hb_.logOmega - std::log((double)(nfield() + 2));
    if (std::log(r.uniform_pos()) >= logA) return;
    double logw;
    const double x = hb_sample(r, logw);
    const int a = newnode(), b = newnode();
    nd[a] = Node{tau0, s, FIELD, -1, -1, -1, 0};
    nd[b] = Node{wrapT(tau0 + d * x), s, FIELD, -1, -1, -1, 0};
    if (d > 0) { nd[a].nafter = 1 - n; nd[b].nafter = n; }
    else { nd[b].nafter = 1 - n; nd[a].nafter = n; }
    list_insert(a);
    list_insert(b);
    field_add(a);
    field_add(b);
    S -= logw;
    facc[0]++;
}

// the inverse: a random field node a and the next node b of its site in direction d, if that is a field node
void Worm::field_remove(Rng& r) {
    fatt[1]++;
    const int nF = nfield();
    if (nF < 2) return;
    const int k = (int)r.below(nF);
    const int a = (k < (int)fl[0].size()) ? fl[0][k] : fl[1][k - fl[0].size()];
    const int d = rdir(r);
    const int s = nd[a].site;
    const int b = d > 0 ? nd[a].next : nd[a].prev;
    if (b == a || nd[b].type != FIELD) return;
    const double ta = nd[a].t, x = distDir(ta, nd[b].t, d);
    const int c = d > 0 ? nd[b].next : nd[b].prev;                       // first event beyond the pair (a if none)
    const double Lmax = (c == a) ? beta : distDir(ta, nd[c].t, d);
    const int n = d > 0 ? nd[nd[a].prev].nafter : nd[a].nafter;          // occupation outside the segment
    const int sg = (n == 0) ? 1 : -1;
    build_hb(s, ta, d, Lmax, sg);                                        // the neighbours only: as for the insertion
    const double logw = hb_logw(x);
    const double logA = -(2.0 * std::log(T->lam[s]) + std::log((double)fsites_.size() * beta) + hb_.logOmega - std::log((double)nF));
    if (std::log(r.uniform_pos()) >= logA) return;
    field_del(a);
    field_del(b);
    list_remove(a);
    list_remove(b);
    if (cnt[s] == 0) nempty[s] = (uint8_t)n;
    freenode(a);
    freenode(b);
    S += logw;
    facc[1]++;
}

// a random field node to a heat-bath time between its neighbouring events (exact conditional draw: always accepted)
void Worm::field_shift(Rng& r) {
    fatt[2]++;
    const int nF = nfield();
    if (nF == 0) return;
    const int k = (int)r.below(nF);
    const int q = (k < (int)fl[0].size()) ? fl[0][k] : fl[1][k - fl[0].size()];
    const int s = nd[q].site;
    const int P = nd[q].prev, Nx = nd[q].next;
    const double Lmax = (P == Nx) ? beta : distUp(nd[P].t, nd[Nx].t);
    build_hb(s, nd[P].t, +1, Lmax, nd[P].nafter - nd[q].nafter);
    const double lwold = hb_logw(distUp(nd[P].t, nd[q].t));
    double lwnew;
    const double xnew = hb_sample(r, lwnew);
    S -= (lwnew - lwold);
    move_time(q, wrapT(nd[P].t + xnew));
    facc[2]++;
}

std::pair<double, double> Worm::tau0_stats() const {
    double m = 0, q = 0;
    for (int s = 0; s < N; ++s) {
        const int o = occ(s, 0.0);
        m += o - 0.5;
        q += (2 * o - 1) * (2 * init_occ[s] - 1);
    }
    return {m, q / N};
}

// ------------------------------------------------------------------------------------------- setup and checks
void Worm::steps_of(int s, std::vector<std::pair<double, int>>& out) const {
    out.clear();
    if (cnt[s] == 0) { out.push_back({0.0, nempty[s]}); return; }
    const int f = first[s];
    out.push_back({0.0, nd[nd[f].prev].nafter});
    int q = f;
    for (int c = 0; c < cnt[s]; ++c) { out.push_back({nd[q].t, nd[q].nafter}); q = nd[q].next; }
}

double Worm::compute_S() const {
    std::vector<std::pair<double, int>> a, b;
    double tot = 0.0;
    for (int s = 0; s < N; ++s) {
        steps_of(s, a);
        for (size_t k = 0; k < a.size(); ++k) {
            const double t1 = (k + 1 < a.size()) ? a[k + 1].first : beta;
            tot -= T->mu[s] * a[k].second * (t1 - a[k].first);
        }
    }
    for (int s = 0; s < N; ++s)
        for (int kk = T->zoff[s]; kk < T->zoff[s + 1]; ++kk) {
            const int k = T->znb[kk];
            if (k < s) continue;
            steps_of(s, a); steps_of(k, b);
            tot += T->zJ[kk] * overlap_int(a, b);
        }
    return tot;
}

std::string Worm::check() const {
    std::ostringstream err;
    long long kinks = 0, fields = 0;
    int worms = 0;
    double xs = 0;
    for (int s = 0; s < N; ++s) {
        if (cnt[s] == 0) continue;
        if (cnt[s] == 1) { err << "site " << s << " has one event"; return err.str(); }
        const int f = first[s];
        int q = f;
        for (int c = 0; c < cnt[s]; ++c) {
            const Node& x = nd[q];
            if (x.site != s) return "site mismatch";
            const int nb = nd[x.prev].nafter;
            if (std::abs(x.nafter - nb) != 1 || x.nafter < 0 || x.nafter > 1) {
                err << "bad occupation at site " << s << " t=" << x.t; return err.str();
            }
            if (c + 1 < cnt[s] && !(nd[x.next].t > x.t)) { err << "unsorted site " << s; return err.str(); }
            if (!(x.t >= 0 && x.t < beta)) { err << "time out of range at site " << s; return err.str(); }
            if (x.type == KINK) {
                const Node& y = nd[x.partner];
                if (y.partner != q || y.t != x.t || y.type != KINK) return "bad kink partner";
                const int dy = y.nafter - nd[y.prev].nafter, dx = x.nafter - nb;
                if (dx + dy != 0) return "kink does not conserve particles";
                if (!(T->t_of(s, y.site) > 0)) return "kink between sites without a hop";
                kinks++;
            } else if (x.type == WORM) {
                worms++;
            } else {
                if (x.type != FIELD || fidx[q] < 0 || flist[q] != ftype(q) || fl[flist[q]][fidx[q]] != q) {
                    err << "bad field node at site " << s << " t=" << x.t; return err.str();
                }
                if (!(T->lam[s] > 0)) return "field node on a site without a field";
                xs += 1.0 / T->lam[s];
                fields++;
            }
            q = x.next;
        }
        if (q != f) { err << "broken ring at site " << s; return err.str(); }
    }
    if (kinks != 2 * nk) { err << "kink count " << kinks / 2 << " vs " << nk; return err.str(); }
    if (worms != (inG ? 2 : 0)) { err << "worm ends " << worms; return err.str(); }
    if (inG && (nd[head].type != WORM || nd[tail].type != WORM)) return "head/tail not worm ends";
    if (fields != nfield() || (!inG && fl[0].size() != fl[1].size())) {
        err << "field nodes " << fields << " vs lists " << fl[0].size() << " + " << fl[1].size(); return err.str();
    }
    if (std::fabs(xs - xsum) > 1e-9 * (1.0 + std::fabs(xs))) { err << "field sum drift " << xsum << " vs " << xs; return err.str(); }
    const double S2 = compute_S();
    if (std::fabs(S2 - S) > 1e-7 * (1.0 + std::fabs(S2))) {
        err.precision(12);
        err << "action drift: running " << S << " scratch " << S2;
        return err.str();
    }
    return "";
}

void Worm::set_beta(double nb) {
    // rescale all event times (order preserved; kink partners get identical values)
    const double r = nb / beta;
    for (int s = 0; s < N; ++s) {
        if (cnt[s] == 0) continue;
        int q = first[s];
        for (int c = 0; c < cnt[s]; ++c) {
            double tn = nd[q].t * r;
            if (tn >= nb) tn = std::nextafter(nb, 0.0);
            nd[q].t = tn;
            q = nd[q].next;
        }
    }
    beta = nb;
    S = compute_S();
    hex_setup();
}

// ------------------------------------------------------------------------------------- hexagon (ring-flip) moves
// A ring flip of hexagon h is three hops on alternate edges ({0,2,4} or {1,3,5}) within a time ~1/Jzz (a "cluster");
// its intermediate states carry two charged tetrahedra (cost Jzz). The worm builds and moves clusters one hop at a
// time through those states, so ring flips diffuse in imaginary time by only ~1/Jzz per update. These moves act on
// whole clusters (Z sector only):
//   insert: flip h on an interval [c3, d1] around a random time tau, bounded by two new clusters;
//   remove: the inverse, for the two clusters nearest to tau;
//   shift:  move the cluster nearest below tau rigidly in imaginary time.
// Inside a flipped interval the hexagon sites may carry only "simple pairs": two hops on the same bond that are
// consecutive on both of its sites (second-order virtual hops). A pair on a hexagon edge stays (both ends flip). A
// pair between hexagon site s and outside site x of tetrahedron T moves to the other outside site of T, the one
// antiparallel to s after the flip. A pair of consecutive field nodes on a hexagon site flips like a simple pair.
// Anything else on the hexagon sites blocks the move. Clusters are identified from (config, tau) by a fixed rule
// (first valid triple of consecutive hexagon events below / above tau), and every move checks that the rule applied
// to the proposed configuration returns the clusters it acted on, so each move and its inverse are paired exactly.
// The action change is recomputed from scratch on the affected sites.
void Worm::hex_setup() {
    hpos_.assign(N, -1);
    amark_.assign(N, 0);
    hex_scales_.clear();
    const double lmin = 1.0 / T->hex_kappa, lmax = 0.5 * beta;
    for (double l = lmin; l < lmax; l *= 4.0) hex_scales_.push_back(l);
    hex_scales_.push_back(lmax);
}

double Worm::log_pmix(double x) const {   // density of the interval-length proposal (mixture of exponentials)
    double s = 0.0;
    for (double l : hex_scales_) s += std::exp(-x / l) / l;
    return std::log(s / (double)hex_scales_.size());
}

double Worm::overlap_int(const std::vector<std::pair<double, int>>& a, const std::vector<std::pair<double, int>>& b) const {
    size_t ia = 0, ib = 0;
    double t = 0.0, tot = 0.0;
    while (true) {
        const double ta = (ia + 1 < a.size()) ? a[ia + 1].first : beta;
        const double tb = (ib + 1 < b.size()) ? b[ib + 1].first : beta;
        const double t1 = std::min(ta, tb);
        tot += a[ia].second * b[ib].second * (t1 - t);
        t = t1;
        if (t >= beta) break;
        if (ta == t1) ++ia;
        if (tb == t1) ++ib;
    }
    return tot;
}

// part of S from the sites in A (distinct) and every zz bond touching them
double Worm::local_action(const std::vector<int>& A) {
    for (int s : A) amark_[s] = 1;
    double tot = 0.0;
    for (int s : A) {
        steps_of(s, la_a_);
        for (size_t k = 0; k < la_a_.size(); ++k) {
            const double t1 = (k + 1 < la_a_.size()) ? la_a_[k + 1].first : beta;
            tot -= T->mu[s] * la_a_[k].second * (t1 - la_a_[k].first);
        }
        for (int kk = T->zoff[s]; kk < T->zoff[s + 1]; ++kk) {
            const int k = T->znb[kk];
            if (amark_[k] && k < s) continue;
            steps_of(k, la_b_);
            tot += T->zJ[kk] * overlap_int(la_a_, la_b_);
        }
    }
    for (int s : A) amark_[s] = 0;
    return tot;
}

// events on the hexagon sites, sorted by time (requires hpos_ set for h)
void Worm::hex_gather(const WormHex& h) {
    hev_.clear();
    for (int i = 0; i < 6; ++i) {
        const int s = h.s[i];
        if (cnt[s] == 0) continue;
        int q = first[s];
        for (int c = 0; c < cnt[s]; ++c, q = nd[q].next) {
            if (nd[q].type == FIELD) {   // field node: no partner; edge -3 never forms a cluster
                hev_.push_back({nd[q].t, q, -1, -3, i, -3});
                continue;
            }
            const int p = nd[q].partner, ps = nd[p].site, j = hpos_[ps];
            if (j >= 0) {
                if (q > p) continue;   // one event per kink
                const int e = ((i + 1) % 6 == j) ? i : (((j + 1) % 6 == i) ? j : -2);
                hev_.push_back({nd[q].t, q, p, e, i, -1});
            } else {
                hev_.push_back({nd[q].t, q, p, -1, i, ps});
            }
        }
    }
    std::sort(hev_.begin(), hev_.end(), [](const HEv& u, const HEv& v) { return u.t < v.t; });
}

bool Worm::hex_triple(int a, int b, int c) const {
    const int ea = hev_[a].edge, eb = hev_[b].edge, ec = hev_[c].edge;
    if (ea < 0 || eb < 0 || ec < 0 || ea == eb || ea == ec || eb == ec) return false;
    return (ea % 2 == eb % 2) && (eb % 2 == ec % 2);
}

int Worm::hex_pos(double tau) const {   // first event above tau, cyclically (hev_ non-empty)
    const int n = (int)hev_.size();
    const int pos = (int)(std::upper_bound(hev_.begin(), hev_.end(), tau, [](double t, const HEv& e) { return t < e.t; }) - hev_.begin());
    return pos % n;
}

// nearest valid triple below tau: lo[0] < lo[1] < lo[2] in time; nb = events strictly between it and tau
bool Worm::hex_down(double tau, int lo[3], int& nb) const {
    const int n = (int)hev_.size();
    if (n < 3) return false;
    const int pos = hex_pos(tau);
    for (int off = 1; off + 2 <= n; ++off) {
        const int j = ((pos - off) % n + n) % n, j1 = (j - 1 + n) % n, j2 = (j - 2 + n) % n;
        if (hex_triple(j, j1, j2)) { lo[2] = j; lo[1] = j1; lo[0] = j2; nb = off - 1; return true; }
    }
    return false;
}

bool Worm::hex_up(double tau, int up[3], int& na) const {
    const int n = (int)hev_.size();
    if (n < 3) return false;
    const int pos = hex_pos(tau);
    for (int off = 0; off + 3 <= n; ++off) {
        const int j = (pos + off) % n, j1 = (j + 1) % n, j2 = (j + 2) % n;
        if (hex_triple(j, j1, j2)) { up[0] = j; up[1] = j1; up[2] = j2; na = off; return true; }
    }
    return false;
}

// the two clusters around tau and the events between them (time order)
bool Worm::hex_rule(double tau, int lo[3], int up[3], std::vector<int>& inter) const {
    const int n = (int)hev_.size();
    int nb, na;
    if (n < 6) return false;
    if (!hex_down(tau, lo, nb) || !hex_up(tau, up, na)) return false;
    if (nb + na + 6 > n) return false;
    const int pos = hex_pos(tau);
    inter.clear();
    for (int k = nb; k >= 1; --k) inter.push_back(((pos - k) % n + n) % n);
    for (int k = 0; k < na; ++k) inter.push_back((pos + k) % n);
    return true;
}

// partition the events 'inter' (time order) into simple pairs
bool Worm::hex_pairs(const std::vector<int>& inter, std::vector<std::array<int, 2>>& pr) {
    pr.clear();
    const int m = (int)inter.size();
    if (m % 2) return false;
    if (evmark_.size() < nd.size()) evmark_.resize(nd.size(), 0);
    for (int k = 0; k < m; ++k) {
        evmark_[hev_[inter[k]].q] = k + 1;
        if (hev_[inter[k]].p >= 0) evmark_[hev_[inter[k]].p] = k + 1;
    }
    std::vector<char> used(m, 0);
    bool ok = true;
    for (int k = 0; k < m && ok; ++k) {
        if (used[k]) continue;
        const HEv& e = hev_[inter[k]];
        if (e.p < 0) {   // field node: must pair with the next node on its site, also a field node
            const int q2 = nd[e.q].next;
            if (q2 == e.q || nd[q2].type != FIELD) { ok = false; break; }
            const int mk = evmark_[q2] - 1;
            if (mk <= k || used[mk]) { ok = false; break; }
            used[k] = used[mk] = 1;
            pr.push_back({inter[k], inter[mk]});
            continue;
        }
        const int q2 = nd[e.q].next, p2 = nd[e.p].next;
        if (q2 == e.q || nd[q2].type != KINK || nd[q2].partner != p2) { ok = false; break; }
        const int mk = evmark_[q2] - 1;
        if (mk <= k || used[mk]) { ok = false; break; }
        used[k] = used[mk] = 1;
        pr.push_back({inter[k], inter[mk]});
    }
    for (int k = 0; k < m; ++k) {
        evmark_[hev_[inter[k]].q] = 0;
        if (hev_[inter[k]].p >= 0) evmark_[hev_[inter[k]].p] = 0;
    }
    return ok;
}

int Worm::hex_xbar(const WormHex& h, int i, int x) const {
    const int im = (i + 5) % 6;
    if (h.out[i][0] == x) return h.out[i][1];
    if (h.out[i][1] == x) return h.out[i][0];
    if (h.out[im][0] == x) return h.out[im][1];
    if (h.out[im][1] == x) return h.out[im][0];
    return -1;
}

// flip the hexagon through the pairs: hexagon nodes change nafter, outside pairs move to xbar
bool Worm::hex_build_mod(const WormHex& h, const std::vector<std::array<int, 2>>& pr, HexMod& m) {
    m.flip.clear(); m.mv.clear();
    for (const auto& pp : pr) {
        const HEv& e1 = hev_[pp[0]];
        const HEv& e2 = hev_[pp[1]];
        if (e1.p < 0) {   // pair of field nodes on a hexagon site: both flip
            m.flip.push_back(e1.q); m.flip.push_back(e2.q);
            continue;
        }
        if (e1.x < 0) {
            m.flip.push_back(e1.q); m.flip.push_back(e1.p); m.flip.push_back(e2.q); m.flip.push_back(e2.p);
            continue;
        }
        m.flip.push_back(e1.q); m.flip.push_back(e2.q);
        const int x = e1.x, xb = hex_xbar(h, e1.hi, x);
        if (xb < 0) return false;
        const double t1 = e1.t, t2 = e2.t;
        if (cnt[xb] > 0) {
            const int pp2 = find_pred(xb, t1, false);
            if (distUp(t1, nd[nd[pp2].next].t) < distUp(t1, t2)) return false;   // xbar busy
        }
        const int c = occ(xb, t1);
        const int ns_new = 1 - nd[nd[e1.q].prev].nafter;   // s just below t1 after the flip
        if (ns_new == c) return false;
        m.mv.push_back({e1.p, e2.p, x, xb, nd[e1.p].nafter, nd[e2.p].nafter, 1 - c, c});
    }
    return true;
}

void Worm::hex_apply_mod(const HexMod& m, bool fwd) {
    for (int q : m.flip) {
        nd[q].nafter ^= 1;
        if (nd[q].type == FIELD) field_retype(q);
    }
    for (const auto& v : m.mv) {
        const int src = fwd ? v.from : v.to, dst = fwd ? v.to : v.from;
        const int rest = fwd ? v.a2 : v.b2;   // occupation of src outside the pair
        list_remove(v.q1); list_remove(v.q2);
        if (cnt[src] == 0) nempty[src] = (uint8_t)rest;
        nd[v.q1].site = dst; nd[v.q2].site = dst;
        nd[v.q1].nafter = fwd ? v.b1 : v.a1;
        nd[v.q2].nafter = fwd ? v.b2 : v.a2;
        list_insert(v.q1); list_insert(v.q2);
    }
}

std::vector<int> Worm::hex_sites(const WormHex& h, const HexMod& m) const {
    std::vector<int> A(h.s.begin(), h.s.end());
    for (const auto& v : m.mv) { A.push_back(v.from); A.push_back(v.to); }
    std::sort(A.begin(), A.end());
    A.erase(std::unique(A.begin(), A.end()), A.end());
    return A;
}

int Worm::hex_add_kink(double t, int a, int b, int na, int nb) {   // returns the smaller node id
    const int qa = newnode(), qb = newnode();
    nd[qa] = Node{t, a, KINK, qb, -1, -1, na};
    nd[qb] = Node{t, b, KINK, qa, -1, -1, nb};
    list_insert(qa); list_insert(qb);
    return std::min(qa, qb);
}

void Worm::hex_del_kink(int q) {
    const int p = nd[q].partner;
    list_remove(q); list_remove(p);
    freenode(q); freenode(p);
}

double Worm::hex_logq(double x1, double x2, double ysum) const {   // log proposal density of an insertion
    return log_pmix(x1) + log_pmix(x2) + 4.0 * std::log(T->hex_kappa) - T->hex_kappa * ysum - std::log(144.0);
}

void Worm::hex_insert(Rng& r, const WormHex& h, double tau) {
    static const int PERM3[6][3] = {{0, 1, 2}, {0, 2, 1}, {1, 0, 2}, {1, 2, 0}, {2, 0, 1}, {2, 1, 0}};
    hatt[0]++;
    const int kL = (int)r.below(6), kU = (int)r.below(6), pL = (int)(r() >> 63), pU = (int)(r() >> 63);
    const double x1 = draw_pmix(r), x2 = draw_pmix(r);
    const double kap = T->hex_kappa;
    const double y1 = r.exponential(kap), y2 = r.exponential(kap);
    const double z1 = r.exponential(kap), z2 = r.exponential(kap);
    const double Lc = y1 + y2, Lin = Lc + x1 + x2, span = Lin + z1 + z2;
    if (span >= beta) return;
    const double c1 = wrapT(tau - x1 - y2 - y1);
    const double tl[3] = {c1, wrapT(c1 + y1), wrapT(c1 + y1 + y2)};
    const double d1 = wrapT(tau + x2);
    const double tu[3] = {d1, wrapT(d1 + z1), wrapT(d1 + z1 + z2)};
    hex_gather(h);
    std::vector<std::pair<double, int>> in;
    for (int k = 0; k < (int)hev_.size(); ++k) {
        const double u = distUp(c1, hev_[k].t);
        if (u >= span) continue;                                  // outside the structure
        if (u <= Lc || u >= Lin) { hblk[0]++; return; }          // inside a cluster window
        in.push_back({u, k});
    }
    int n0[6];
    for (int i = 0; i < 6; ++i) n0[i] = occ(h.s[i], c1);
    for (int i = 0; i < 6; ++i) if (n0[i] == n0[(i + 1) % 6]) return;   // not flippable
    std::sort(in.begin(), in.end());
    std::vector<int> inter;
    for (auto& v : in) inter.push_back(v.second);
    std::vector<std::array<int, 2>> pr;
    HexMod m;
    if (!hex_pairs(inter, pr) || !hex_build_mod(h, pr, m)) { hblk[0]++; return; }
    const std::vector<int> A = hex_sites(h, m);
    const double S0 = local_action(A);
    hex_apply_mod(m, true);
    int newq[6];
    for (int k = 0; k < 3; ++k) {
        const int e = pL + 2 * PERM3[kL][k], f = (e + 1) % 6;
        newq[k] = hex_add_kink(tl[k], h.s[e], h.s[f], 1 - n0[e], 1 - n0[f]);
    }
    for (int k = 0; k < 3; ++k) {
        const int e = pU + 2 * PERM3[kU][k], f = (e + 1) % 6;
        newq[3 + k] = hex_add_kink(tu[k], h.s[e], h.s[f], n0[e], n0[f]);
    }
    const double S1 = local_action(A);
    hex_gather(h);
    int lo[3], up[3];
    std::vector<int> inter2;
    bool ok = hex_rule(tau, lo, up, inter2);
    for (int k = 0; k < 3 && ok; ++k) ok = (hev_[lo[k]].q == newq[k]) && (hev_[up[k]].q == newq[3 + k]);
    const double logR = 6.0 * std::log(T->hex_t) - (S1 - S0) - hex_logq(x1, x2, y1 + y2 + z1 + z2);
    if (ok && std::log(r.uniform_pos()) < logR) { S += S1 - S0; nk += 6; hacc[0]++; return; }
    for (int k = 0; k < 6; ++k) hex_del_kink(newq[k]);
    hex_apply_mod(m, false);
    for (int i = 0; i < 6; ++i) if (cnt[h.s[i]] == 0) nempty[h.s[i]] = (uint8_t)n0[i];
}

void Worm::hex_remove(const WormHex& h, double tau, Rng& r) {
    hatt[1]++;
    hex_gather(h);
    int lo[3], up[3];
    std::vector<int> inter;
    if (!hex_rule(tau, lo, up, inter)) return;
    double c[3], d[3];
    for (int k = 0; k < 3; ++k) { c[k] = hev_[lo[k]].t; d[k] = hev_[up[k]].t; }
    const double y1 = distUp(c[0], c[1]), y2 = distUp(c[1], c[2]), x1 = distUp(c[2], tau);
    const double x2 = distUp(tau, d[0]), z1 = distUp(d[0], d[1]), z2 = distUp(d[1], d[2]);
    int n0[6];   // state below the lower cluster
    for (int k = 0; k < 3; ++k) {
        const int q = hev_[lo[k]].q, p = hev_[lo[k]].p;
        n0[hpos_[nd[q].site]] = 1 - nd[q].nafter;
        n0[hpos_[nd[p].site]] = 1 - nd[p].nafter;
    }
    for (int i = 0; i < 6; ++i) if (n0[i] == n0[(i + 1) % 6]) return;
    std::vector<std::array<int, 2>> pr;
    HexMod m;
    if (!hex_pairs(inter, pr) || !hex_build_mod(h, pr, m)) { hblk[1]++; return; }
    const std::vector<int> A = hex_sites(h, m);
    const double S0 = local_action(A);
    struct Rec { double t; int a, b, na, nb; } rec[6];
    for (int k = 0; k < 6; ++k) {
        const int q = hev_[k < 3 ? lo[k] : up[k - 3]].q, p = nd[q].partner;
        rec[k] = {nd[q].t, nd[q].site, nd[p].site, nd[q].nafter, nd[p].nafter};
        hex_del_kink(q);
    }
    for (int i = 0; i < 6; ++i) if (cnt[h.s[i]] == 0) nempty[h.s[i]] = (uint8_t)n0[i];
    hex_apply_mod(m, true);
    const double S1 = local_action(A);
    const double logR = -6.0 * std::log(T->hex_t) - (S1 - S0) + hex_logq(x1, x2, y1 + y2 + z1 + z2);
    if (std::log(r.uniform_pos()) < logR) { S += S1 - S0; nk -= 6; hacc[1]++; return; }
    hex_apply_mod(m, false);
    for (int k = 0; k < 6; ++k) hex_add_kink(rec[k].t, rec[k].a, rec[k].b, rec[k].na, rec[k].nb);
}

void Worm::hex_shift(Rng& r, const WormHex& h, double tau) {
    hatt[2]++;
    hex_gather(h);
    int lo[3], nb;
    if (!hex_down(tau, lo, nb)) return;
    const double c1 = hev_[lo[0]].t, c3 = hev_[lo[2]].t, Lw = distUp(c1, c3);
    const double D = draw_pmix(r);
    const int sg = rdir(r);
    if (Lw + D >= beta) return;
    const double base = (sg > 0) ? c1 : wrapT(c1 - D);
    const int cq[3] = {hev_[lo[0]].q, hev_[lo[1]].q, hev_[lo[2]].q};
    std::vector<std::pair<double, int>> gap;
    for (int k = 0; k < (int)hev_.size(); ++k) {
        if (k == lo[0] || k == lo[1] || k == lo[2]) continue;
        const double u = distUp(base, hev_[k].t);
        if (u >= Lw + D) continue;
        if (D > Lw && u > Lw && u < D) gap.push_back({u, k});
        else { hblk[2]++; return; }
    }
    std::sort(gap.begin(), gap.end());
    std::vector<int> inter;
    for (auto& v : gap) inter.push_back(v.second);
    std::vector<std::array<int, 2>> pr;
    HexMod m;
    if (!hex_pairs(inter, pr) || !hex_build_mod(h, pr, m)) { hblk[2]++; return; }
    const std::vector<int> A = hex_sites(h, m);
    const double S0 = local_action(A);
    hex_apply_mod(m, true);
    double told[3];
    for (int k = 0; k < 3; ++k) {
        const int q = cq[k], p = nd[q].partner;
        told[k] = nd[q].t;
        const double tn = wrapT(told[k] + sg * D);
        list_remove(q); list_remove(p);
        nd[q].t = tn; nd[p].t = tn;
        list_insert(q); list_insert(p);
    }
    const double S1 = local_action(A);
    hex_gather(h);
    int lo2[3], nb2;
    bool ok = hex_down(tau, lo2, nb2);
    for (int k = 0; k < 3 && ok; ++k) ok = (hev_[lo2[k]].q == cq[k]);
    if (ok && std::log(r.uniform_pos()) < -(S1 - S0)) { S += S1 - S0; hacc[2]++; return; }
    for (int k = 0; k < 3; ++k) {
        const int q = cq[k], p = nd[q].partner;
        list_remove(q); list_remove(p);
        nd[q].t = told[k]; nd[p].t = told[k];
        list_insert(q); list_insert(p);
    }
    hex_apply_mod(m, false);
}

void Worm::hex_move(Rng& r) {
    const auto& hexes = T->spec.hexes;
    if (hexes.empty() || inG) return;
    const WormHex& h = hexes[r.below(hexes.size())];
    const double tau = r.uniform() * beta;
    for (int i = 0; i < 6; ++i) hpos_[h.s[i]] = i;
    const double x = r.uniform();
    if (x < 1.0 / 3.0) hex_insert(r, h, tau);
    else if (x < 2.0 / 3.0) hex_remove(h, tau, r);
    else hex_shift(r, h, tau);
    for (int i = 0; i < 6; ++i) hpos_[h.s[i]] = -1;
}

}  // namespace qmc
