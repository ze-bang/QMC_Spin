// C++ unit tests. Minimal harness: each CHECK prints on failure; exit code = number of failures.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <set>
#include <string>
#include <vector>

#include "qmc/io.hpp"
#include "qmc/jackknife.hpp"
#include "qmc/lattice.hpp"
#include "qmc/model.hpp"
#include "qmc/sse_core.hpp"
#include "qmc/sse_xxz.hpp"

using namespace qmc;
static int fails = 0, checks = 0;
#define CHECK(c) do { ++checks; if (!(c)) { ++fails; std::printf("FAIL %s:%d  %s\n", __FILE__, __LINE__, #c); } } while (0)

static void test_rng() {
    uint64_t x = 0;
    CHECK(splitmix64(x) == 0xe220a8397b1dcdafULL);               // SplitMix64 reference value, seed 0
    Rng r; r.s = {1, 2, 3, 4};
    CHECK(r() == 41943041ULL);                                     // rotl(1+4, 23) + 1
    Rng a(1, 0), b(1, 0), c(1, 1), d(2, 0);
    const uint64_t a0 = a();
    CHECK(a0 == b());
    CHECK(a0 != c() && a0 != d());
    CHECK(Rng(1, 0)() == 0x15cf933a345eda5aULL);                   // pins the stream map (rng_name v1)
    Rng j(5, 0); j.jump();
    CHECK(j.s != Rng(5, 0).s);
    Rng u(7, 0);
    const int K = 7, n = 700000;
    std::vector<int> h(K, 0);
    for (int i = 0; i < n; ++i) ++h[u.below(K)];
    double chi2 = 0;
    for (int v : h) chi2 += (v - n / K) * double(v - n / K) / (n / K);
    CHECK(chi2 < 22.5);                                            // 6 dof, p ~ 0.001
    double s = 0;
    for (int i = 0; i < 100000; ++i) { const double v = u.uniform(); CHECK(v >= 0 && v < 1); s += v; }
    CHECK(std::abs(s / 100000 - 0.5) < 0.005);
}

static int degree_ok(const Cluster& c, int shell, int z) {
    std::vector<int> deg(c.n, 0);
    for (auto& b : c.bonds(shell)) { ++deg[b.i]; ++deg[b.j]; }
    for (int d : deg) if (d != z) return 0;
    return 1;
}

static void test_lattice() {
    struct C { const char* spec; int n, z; };
    for (C c : {C{"chain:L=8", 8, 2}, C{"square:L=4", 16, 4}, C{"triangular:L=4", 16, 6}, C{"honeycomb:L=3", 18, 3},
                C{"kagome:L=3", 27, 4}, C{"pyrochlore:L=1", 16, 6}, C{"pyrochlore:L=2", 128, 6},
                C{"pyrochlore:N=32", 32, 6}, C{"pyrochlore:N=64", 64, 6}}) {
        const Cluster cl = Cluster::named(c.spec);
        CHECK(cl.n == c.n);
        CHECK(degree_ok(cl, 1, c.z));
        CHECK((int)cl.bonds(1).size() == c.n * c.z / 2);
    }
    const Cluster p = Cluster::named("pyrochlore:L=2");
    CHECK((int)p.tets.size() == p.n / 2);
    for (auto& t : p.tets)                                          // tetrahedron sites are mutual nearest neighbours
        for (int x = 0; x < 4; ++x)
            for (int y = x + 1; y < 4; ++y) {
                const Vec3 d = p.min_image({p.pos[t[y]][0] - p.pos[t[x]][0], p.pos[t[y]][1] - p.pos[t[x]][1], p.pos[t[y]][2] - p.pos[t[x]][2]});
                CHECK(std::abs(std::sqrt(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]) - std::sqrt(2.0) / 4) < 1e-9);
            }
    // translation symmetry: shifting every site by a primitive vector permutes the sites
    std::set<int> img;
    for (int s = 0; s < p.n; ++s) { IVec3 c = p.cell[s / 4]; c[0] += 1; img.insert(p.site(c, p.sub[s])); }
    CHECK((int)img.size() == p.n);
    bool threw = false;
    try { Cluster::named("chain:L=1").bonds(1); } catch (const std::invalid_argument&) { threw = true; }
    CHECK(threw);
}

static void test_model() {
    const Cluster p = Cluster::named("pyrochlore:L=1");
    CHECK(pyrochlore_xxz(p, 1, 0.05).is_sign_free());
    CHECK(!pyrochlore_xxz(p, 1, -0.05).is_sign_free());
    CHECK(pyrochlore_xxz(p, 1, 0.05, 0, 0.01).is_sign_free());
    const Cluster sq = Cluster::named("square:L=4");
    Model h = xxz(sq, 1, 1.0, 1.0);
    CHECK(!h.is_sign_free());
    h.gauge.resize(sq.n);
    for (int s = 0; s < sq.n; ++s) { const IVec3 c = sq.cell[s]; h.gauge[s] = ((c[0] + c[1]) % 2) ? -1 : 1; }
    CHECK(h.is_sign_free());                                        // Marshall sublattice rotation
    CHECK(pyrochlore_xxz(p, 1, 0.05).hash() == pyrochlore_xxz(p, 1, 0.05).hash());
    CHECK(pyrochlore_xxz(p, 1, 0.05).hash() != pyrochlore_xxz(p, 1, 0.0500000001).hash());
    std::vector<std::pair<uint64_t, double>> out;
    Model m(4);
    m.add("loop", {{0, 1, 2, 3}}, {0.5});
    m.offdiag(0b0101, out);
    CHECK(out.size() == 1 && out[0].first == 0b1010 && out[0].second == -0.5);
    m.offdiag(0b0011, out);
    CHECK(out.empty());
}

static void test_ice() {
    const Cluster p = Cluster::named("pyrochlore:L=2");
    IceSampler ice(p);
    CHECK(ice.is_ice());
    Rng r(3, 0);
    ice.sample(r, 50);
    CHECK(ice.is_ice());
    const IVec3 P = ice.polarization();
    for (int k = 0; k < 2000; ++k) ice.loop_move(r, false);
    CHECK(ice.is_ice());
    CHECK(ice.polarization() == P);
    const IVec3 zero{0, 0, 0};
    CHECK(ice.sample(r, 20, &zero));
    CHECK(ice.polarization() == zero && ice.is_ice());
    int hex = 0;
    for (auto& l : p.loops(6)) hex += l.type == 0;
    CHECK(hex == p.n);                                              // one hexagon per site
}

static void test_observable() {
    Rng r(11, 0);
    Observable o("ar1", 64);
    const double rho = 0.9;
    double x = 0;
    for (int i = 0; i < (1 << 21); ++i) {
        const double g = std::sqrt(-2 * std::log(r.uniform_pos())) * std::cos(2 * M_PI * r.uniform());
        x = rho * x + std::sqrt(1 - rho * rho) * g;
        o.add(x);
    }
    const double tau = (1 + rho) / (2 * (1 - rho));                // 9.5
    CHECK(std::abs(o.tau_int() - tau) < 0.2 * tau);
    CHECK(o.plateau());
    CHECK(o.done_bins.size() == (1u << 21) / 64);
    Checkpoint c;
    c.put_obs("o", o); c.put_rng("r", r);
    const auto path = std::filesystem::temp_directory_path() / "qmc_test_ckpt.bin";
    c.save(path);
    Observable o2("ar1", 64);
    Rng r2;
    Checkpoint d = Checkpoint::load(path);
    d.get_obs("o", o2); d.get_rng("r", r2);
    CHECK(o2.mean() == o.mean() && o2.binned_error() == o.binned_error() && r2() == r());
    std::filesystem::remove(path);
}

// Block jackknife (qmc/jackknife.hpp): every bin enters the value and the error. Regression for the a07e8b3 qmc-worm
// copy, whose 32 blocks of nb / 32 bins dropped the last nb % 32 bins (40 bins: the last 8).
static void test_jackknife() {
    Rng r(11, 0);
    auto normal = [&]() { double u = r.uniform(), v = r.uniform(); return std::sqrt(-2 * std::log(1 - u)) * std::cos(6.283185307179586 * v); };
    auto id = [](const std::vector<double>& m) { return m[0]; };
    for (int nb : {7, 32, 40, 63, 64, 100}) {
        std::vector<std::vector<double>> bins(nb, std::vector<double>(1));
        double s = 0;
        for (auto& b : bins) { b[0] = normal(); s += b[0]; }
        const auto j = qmc::block_jackknife(bins, id, 32);
        CHECK(std::abs(j.first - s / nb) < 1e-13);                      // the value is the mean of all nb bins
        // for the mean, the pseudo-values are the block means: var = (1/B) sum_j m_j/(n - m_j) (ybar_j - ybar)^2
        const int B = std::min(nb, 32), per = nb / B, rem = nb % B;
        double v = 0;
        for (int jb = 0, b = 0; jb < B; ++jb) {
            const int m = per + (jb < rem ? 1 : 0);
            double y = 0;
            for (int i = 0; i < m; ++i, ++b) y += bins[b][0];
            y /= m;
            v += double(m) / (nb - m) * (y - s / nb) * (y - s / nb);
        }
        CHECK(std::abs(j.second - std::sqrt(v / B)) < 1e-12 * (1 + j.second));
        // the last bin matters (the old copy ignored it whenever nb % 32 != 0)
        auto b2 = bins;
        b2.back()[0] += 1.0;
        CHECK(std::abs(qmc::block_jackknife(b2, id, 32).first - j.first - 1.0 / nb) < 1e-13);
    }
    // equal blocks: the usual (B - 1)/B sum (f_-j - fbar)^2 for a nonlinear estimator (ratio)
    {
        std::vector<std::vector<double>> bins(64, std::vector<double>(2));
        for (auto& b : bins) { b[0] = 1 + 0.1 * normal(); b[1] = 2 + 0.1 * normal(); }
        auto ratio = [](const std::vector<double>& m) { return m[0] / m[1]; };
        const auto j = qmc::block_jackknife(bins, ratio, 32);
        double t0 = 0, t1 = 0;
        for (auto& b : bins) { t0 += b[0]; t1 += b[1]; }
        std::vector<double> fj(32);
        double fb = 0;
        for (int k = 0; k < 32; ++k) {
            const double a = t0 - bins[2 * k][0] - bins[2 * k + 1][0], c = t1 - bins[2 * k][1] - bins[2 * k + 1][1];
            fj[k] = a / c; fb += fj[k] / 32;
        }
        double v = 0;
        for (double x : fj) v += (x - fb) * (x - fb);
        CHECK(std::abs(j.first - t0 / t1) < 1e-14);
        CHECK(std::abs(j.second - std::sqrt(31.0 / 32 * v)) < 1e-12);
    }
    // calibration with unequal blocks: 40 iid bins, <error^2> = 1/40 within 6 % over 3000 trials
    {
        double se2 = 0;
        const int trials = 3000;
        for (int t = 0; t < trials; ++t) {
            std::vector<std::vector<double>> bins(40, std::vector<double>(1));
            for (auto& b : bins) b[0] = normal();
            const auto j = qmc::block_jackknife(bins, id, 32);
            se2 += j.second * j.second / trials;
        }
        CHECK(std::abs(se2 * 40 - 1) < 0.06);
    }
}

// Loops per sweep in thermalization (qmc/sse_xxz.hpp LoopAdapt) on synthetic loop lengths with a heavy tail: one loop
// in 500 is a giant of 60 n visits, the others n / 100, so the mean loop is 0.12998 n and 2n visits per sweep need
// 15.4 loops. The rule of earlier builds (nloops halfway to this sweep's own visits -> 2n) is kept here as the
// reference that fails: it follows the typical sweep (no giant), and its mean visits per sweep run ~9 times the target.
static void test_loop_adapt() {
    const int64_t n = 100000;
    const double target = 2.0 * double(n);
    auto phase = [&](Rng& r, int64_t K) {
        uint64_t v = 0;
        for (int64_t i = 0; i < K; ++i) v += r.below(500) == 0 ? uint64_t(60 * n) : uint64_t(n / 100);
        return v;
    };
    const int therm = 20000, tail = 10000;
    for (int rule = 0; rule < 2; ++rule) {                  // 0: LoopAdapt, 1: the earlier rule
        Rng r(5, 0);
        LoopAdapt la;
        int64_t K = 1;
        double sum = 0;
        for (int s = 0; s < therm; ++s) {
            const uint64_t v = phase(r, K);
            if (s >= therm - tail) sum += double(v);
            if (rule == 0) K = la.update(K, v, K, n);
            else K = std::max<int64_t>(1, (K + (int64_t)std::llround(double(K) * target / double(v))) / 2);
        }
        const double cost = sum / tail / target;            // mean visits per sweep / 2n, last 10000 sweeps
        std::printf("loop adaptation, heavy-tailed loops: %s rule: mean visits per sweep = %.2f x 2n, final nloops %lld\n",
                    rule ? "earlier" : "LoopAdapt", cost, (long long)K);
        if (rule == 0) { CHECK(cost > 0.6 && cost < 1.6); CHECK(K >= 11 && K <= 21); }
        else CHECK(cost > 3.0);
    }
    // constant loop length n / 10: exactly 20 loops, reached with at most 2 K + 1 per sweep (1, 3, 7, 15, 20)
    {
        LoopAdapt la;
        int64_t K = 1;
        std::vector<int64_t> path;
        for (int s = 0; s < 100; ++s) { K = la.update(K, uint64_t(K) * uint64_t(n / 10), K, n); path.push_back(K); }
        CHECK(path[0] == 3 && path[1] == 7 && path[2] == 15 && path[3] == 20 && K == 20);
    }
    // a loop phase stopped by the hang guard (1e4 (4n + 100) visits after 37 loops) lowers nloops at once
    {
        LoopAdapt la;
        int64_t K = 100;
        for (int s = 0; s < 3000; ++s) K = la.update(K, uint64_t(K) * uint64_t(n / 50), K, n);
        CHECK(K == 100);
        K = la.update(K, uint64_t(1e4 * double(4 * n + 100)), 37, n);
        CHECK(K >= 1 && K <= 10);
    }
    // nothing to adapt from: no loops or an empty string leave nloops alone
    {
        LoopAdapt la;
        CHECK(la.update(9, 0, 0, n) == 9 && la.update(9, 100, 3, 0) == 9 && la.sweeps == 0);
        CHECK(la.update(9, 0, 0, 0, n, 4.0) == 9 && la.update(9, 100, 100, 3, 0, 4.0) == 9 && la.sweeps == 0);
    }
    // second form (SseGeneral) with no loop longer than 2n (steps_capped = steps): the first form's nloops, sweep for
    // sweep
    {
        Rng r(11, 0);
        LoopAdapt a, b;
        int64_t Ka = 1, Kb = 1;
        bool same = true;
        for (int s = 0; s < 2000; ++s) {
            uint64_t v = 0;
            for (int64_t i = 0; i < Ka; ++i) v += 1 + r.below(uint64_t(2 * n));
            Ka = a.update(Ka, v, Ka, n);
            Kb = b.update(Kb, v, v, Kb, n, 4.0);
            same = same && Ka == Kb;
        }
        CHECK(same && a.visits == b.visits && b.capped == b.visits);
    }
    // qmc-gsse's failing sequence: 12-site transverse-field Ising ring at the critical field, T = 0.005, the run with
    // master seed 12. Adapting sweeps as recorded (nloops, visits, loops tried, n; at sweep 8 a loop undone by the hang
    // guard is left out, as SseGeneral passes it), then at sweep 9 one loop of 16189237 visits among 255 tries that made
    // 67639 other visits on n = 5086. After it, typical sweeps: n = 5200, 23 visits per try. The first form drops to 1
    // loop per sweep and stays there for tens of sweeps; the engine then still had a configuration that one loop per
    // sweep could not equilibrate, which kept making such loops, and nloops stayed at 1 through thermalization. The
    // second form (long_ratio 4) drops to about 10 and is back near the 2n / 23 = 452 of the typical loops.
    {
        struct Sw { int64_t K; uint64_t v; int64_t tried, n; };
        const std::vector<Sw> rec = {{1, 8, 1, 54},      {3, 0, 3, 228},     {3, 0, 3, 528},       {3, 1, 3, 1009},
                                     {7, 1, 7, 1697},    {15, 8, 15, 2576},  {31, 88, 31, 3552},   {63, 1638, 63, 4259},
                                     {127, 1245, 45, 4818}};
        LoopAdapt a, b;
        for (const Sw& w : rec) { a.update(w.K, w.v, w.tried, w.n); b.update(w.K, w.v, w.v, w.tried, w.n, 4.0); }
        CHECK(a.sweeps == 7 && b.sweeps == 7 && a.visits == b.visits);
        const int64_t n9 = 5086;
        int64_t Ka = a.update(255, 16256876, 255, n9);
        int64_t Kb = b.update(255, 16256876, 67639 + 2 * n9, 255, n9, 4.0);
        std::printf("loop adaptation, qmc-gsse failing sequence: after the long loop first form %lld, second form %lld\n",
                    (long long)Ka, (long long)Kb);
        CHECK(Ka == 1);
        CHECK(Kb >= 5 && Kb <= 20);
        int64_t maxa = Ka, Kb40 = 0;
        std::string pa, pb;
        for (int s = 1; s <= 120; ++s) {
            Ka = a.update(Ka, uint64_t(23 * Ka), Ka, 5200);
            Kb = b.update(Kb, uint64_t(23 * Kb), uint64_t(23 * Kb), Kb, 5200, 4.0);
            if (s <= 40) maxa = std::max(maxa, Ka);
            if (s == 40) Kb40 = Kb;
            if (s % 10 == 0) { pa += " " + std::to_string(Ka); pb += " " + std::to_string(Kb); }
        }
        std::printf("  every 10th sweep after it: first form%s; second form%s\n", pa.c_str(), pb.c_str());
        CHECK(maxa <= 3);
        CHECK(Kb40 >= 50);
        CHECK(Kb >= 300 && Kb <= 460);
    }
}

// Reference sweep of the directed-loop SSE: the earlier SseXxz::sweep, before the vertex list was
// built inside the diagonal pass. Kept in its old structure: diagonal pass (sse_diagonal without the
// vertex() hook), a second pass over the string for the vertex list, a walk over every site's links for the same-link
// term of G, the loops (exit chosen by a scan), and the write-back through the operator slots. The fast sweep must
// give the same configuration, G sample and RNG stream bit for bit (fixed-seed output unchanged).
struct RefXxz {
    const XxzTables& t;
    double beta;
    std::vector<uint8_t> spin;
    std::vector<int32_t> ops;
    int64_t n = 0, nloops = 1;
    bool adapt = true;
    double loop_cap = 1e4;
    LoopAdapt adapt_state;
    uint64_t aborts = 0;
    std::vector<double> gsub, gcls;
    std::vector<int32_t> vb;
    std::vector<int64_t> vpos, link, first, last;
    std::vector<uint8_t> vleg, vsave;
    std::vector<double> same, graw_sub, graw_cls;

    static bool is_diag(int s) { return ((s >> 2) & 3) == (s & 3); }
    struct Diag {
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
    void build() {
        const int N = t.N;
        vb.resize(n); vpos.resize(n); vleg.resize(n); link.resize((size_t)n * 4);
        first.assign(N, -1); last.assign(N, -1);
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
            vleg[v] = (uint8_t)s; vb[v] = b; vpos[v] = p;
            for (int k = 0; k < 2; ++k) {
                const int site = k ? j : i;
                const int64_t lo = v * 4 + k, hi = v * 4 + 2 + k;
                if (last[site] >= 0) { link[last[site]] = lo; link[lo] = last[site]; }
                else first[site] = lo;
                last[site] = hi;
            }
            ++v;
        }
        for (int i = 0; i < N; ++i)
            if (first[i] >= 0) { link[first[i]] = last[i]; link[last[i]] = first[i]; }
        same.assign(N, 0.0);
        for (int i = 0; i < N; ++i) {
            if (first[i] < 0) { same[i] = double(n + 1) * double(n + 2); continue; }
            int64_t leg = first[i];
            double sm = 0;
            do {
                const int64_t a = leg >> 2, nxt = link[leg + 2], b = nxt >> 2;
                const double g = b > a ? double(b - a) : double(n - a + b + 1);
                sm += g * (g + 1);
                leg = nxt;
            } while (leg != first[i]);
            same[i] = sm;
        }
    }
    void loops(Rng& r) {
        const int N = t.N, S = t.nsub;
        const int64_t nleg = 4 * n, m = n + 1;
        graw_sub.assign(S * S, 0.0);
        if (t.has_classes) graw_cls.assign(t.meas.nclass, 0.0);
        if (n == 0) return;
        vsave = vleg;
        const uint64_t cap = uint64_t(loop_cap * double(nleg + 100));
        uint64_t steps = 0;
        auto leg_site = [&](int64_t L) { const auto& b = t.bonds[vb[L >> 2]]; return (L & 1) ? b.j : b.i; };
        auto link_gaps = [&](int64_t L, int64_t& s, int64_t& g) {
            const int64_t v = L >> 2, o = link[L] >> 2;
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
                const auto& ty = t.types[t.bonds[vb[v]].type];
                const int s = vleg[v];
                const double u = r.uniform();
                const auto& Pc = ty.Pc[s][l];
                int x = 0;
                while (x < 3 && u >= Pc[x]) ++x;
                vleg[v] = uint8_t(s ^ (1 << l) ^ (1 << x));
                ++steps;
                const int64_t k = (v << 2) | x;
                if (k == e0) break;
                j = link[k];
                if (j == e0) break;
                const int sh = leg_site(j);
                int64_t hs, hg;
                link_gaps(j, hs, hg);
                double w = double(tg) * double(hg);
                if (sh != st) w += double(ov(ts, ts + tg, hs, hs + hg) + ov(ts, ts + tg, hs + m, hs + m + hg) + ov(ts + m, ts + m + tg, hs, hs + hg));
                w *= gt * t.gauge[sh];
                graw_sub[subt * S + t.meas.group[sh]] += w;
                if (cls_row) graw_cls[cls_row[sh]] += w;
                if (steps > cap) { aborted = true; break; }
            }
            ++done;
        }
        const int64_t started = done;
        if (aborted) {
            vleg = vsave;
            ++aborts;
            std::fill(graw_sub.begin(), graw_sub.end(), 0.0);
            std::fill(graw_cls.begin(), graw_cls.end(), 0.0);
            done = 0;
        }
        if (adapt) nloops = adapt_state.update(nloops, steps, started, n);
        const double f = done > 0 ? 2.0 * double(n) * beta / (double(n + 1) * double(n + 2)) / double(done) : 0.0;
        for (auto& x : graw_sub) x *= f;
        for (auto& x : graw_cls) x *= f;
    }
    void sweep(Rng& r) {
        Diag pol{t, spin};
        sse_diagonal(ops, n, beta * t.Lambda, t.alias, t.alias_code, r, pol);
        if (const int64_t len = sse_cutoff_target((int64_t)ops.size(), n)) sse_grow(ops, n, len, r);
        build();
        loops(r);
        const int S = t.nsub, N = t.N;
        const double fs = beta / (double(n + 1) * double(n + 2));
        std::vector<double> gs = graw_sub;
        gs.resize(S * S, 0.0);
        for (int i = 0; i < N; ++i) gs[t.meas.group[i] * (S + 1)] += fs * same[i];
        gsub.assign(S * S, 0.0);
        for (int k = 0; k < S * S; ++k) gsub[k] = gs[k] / N;
        if (t.has_classes) {
            std::vector<double> gc = graw_cls;
            gc.resize(t.meas.nclass, 0.0);
            for (int i = 0; i < N; ++i) gc[t.meas.pair_class[(size_t)i * N + i]] += fs * same[i];
            gcls.assign(t.meas.nclass, 0.0);
            for (int c = 0; c < t.meas.nclass; ++c) gcls[c] = gc[c] / t.class_size[c];
        }
        for (int64_t v = 0; v < n; ++v) ops[vpos[v]] = 1 + 2 * vb[v] + (is_diag(vleg[v]) ? 0 : 1);
        for (int i = 0; i < N; ++i) {
            if (first[i] < 0) { spin[i] = (uint8_t)r.below(2); continue; }
            spin[i] = (vleg[first[i] >> 2] >> (first[i] & 3)) & 1;
        }
    }
};

// SseXxz::sweep = the reference sweep, bit for bit, every sweep: a 16-site pyrochlore in a field (sublattice and
// class-resolved G), a hot chain in a field (sites without operators: empty-site G term and fresh random spins), a
// square lattice from a 16-slot string (cutoff growth in the first sweeps; staggering and windings), and forced hang
// guard aborts (loop phase undone). Thermalization (loop-number adaptation) then frozen nloops, as qmc-sse runs.
static void test_sse_xxz_reference() {
    struct Case { const char* name; std::string cluster; int kind; double a, b, beta; int64_t cutoff; double cap; int sweeps; };
    const Case cases[] = {
        {"pyrochlore16 field", "pyrochlore:L=1", 0, 0.06, 0.05, 8.0, 64, 1e4, 400},
        {"chain12 hot", "chain:L=12", 1, 1.0, 0.3, 0.15, 64, 1e4, 400},
        {"square4 cutoff growth", "square:L=4", 1, 1.0, 0.0, 3.0, 16, 1e4, 300},
        {"pyrochlore16 aborts", "pyrochlore:L=1", 0, 0.08, 0.0, 20.0, 64, 0.02, 300},
    };
    for (const Case& cs : cases) {
        const Cluster c = Cluster::named(cs.cluster);
        Model m = cs.kind == 0 ? pyrochlore_xxz(c, 1.0, cs.a, cs.b, 0.0) : xxz(c, 1, 1.0, cs.a, cs.b);
        if (!m.is_sign_free()) CHECK(find_gauge(m));
        const std::vector<Vec3> disp = cs.kind == 0 ? pyrochlore_bond_displacements(c) : bond_displacements(c, 1);
        const XxzTables tab(m, xxz_measure(c, disp, 1024), -1.0);
        SseXxz a(tab, cs.beta);
        Rng ra(77, 3);
        a.randomize(ra, cs.cutoff);
        a.loop_cap = cs.cap;
        a.timing = cs.kind == 1;                  // the phase timers must not change anything
        RefXxz b{tab, cs.beta};
        b.spin = a.spin;
        b.ops = a.ops;
        b.loop_cap = cs.cap;
        Rng rb = ra;
        int bad = -1;
        uint64_t empty_sites = 0;
        for (int s = 0; s < cs.sweeps && bad < 0; ++s) {
            if (s == cs.sweeps / 2) a.adapt = b.adapt = false;
            a.sweep(ra, true);
            b.sweep(rb);
            for (int i = 0; i < tab.N; ++i) empty_sites += b.first[i] < 0;
            const bool same = a.spin == b.spin && a.ops == b.ops && a.n == b.n && a.nloops == b.nloops &&
                              a.aborts == b.aborts && a.gsub == b.gsub && a.gcls == b.gcls && ra.s == rb.s;
            if (!same) bad = s;
        }
        std::printf("sse-xxz sweep vs reference, %s: %s (n %lld, cutoff %zu, nloops %lld, grows %llu, aborts %llu, empty-site visits %llu)\n",
                    cs.name, bad < 0 ? "identical" : ("differs at sweep " + std::to_string(bad)).c_str(), (long long)a.n,
                    a.ops.size(), (long long)a.nloops, (unsigned long long)a.grow_events, (unsigned long long)a.aborts,
                    (unsigned long long)empty_sites);
        CHECK(bad < 0);
        CHECK(a.check().empty());
        if (cs.cutoff == 16) CHECK(a.grow_events > 0);
        if (cs.cap < 1) CHECK(a.aborts > 0);
        if (cs.kind == 1 && cs.beta < 1) CHECK(empty_sites > 0);
    }
}

int main() {
    test_rng(); test_lattice(); test_model(); test_ice(); test_observable(); test_jackknife(); test_loop_adapt();
    test_sse_xxz_reference();
    std::printf("%d checks, %d failures\n", checks, fails);
    return fails ? 1 : 0;
}
