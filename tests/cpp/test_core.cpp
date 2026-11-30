// C++ unit tests. Minimal harness: each CHECK prints on failure; exit code = number of failures.
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <set>

#include "qmc/io.hpp"
#include "qmc/jackknife.hpp"
#include "qmc/lattice.hpp"
#include "qmc/model.hpp"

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

int main() {
    test_rng(); test_lattice(); test_model(); test_ice(); test_observable(); test_jackknife();
    std::printf("%d checks, %d failures\n", checks, fails);
    return fails ? 1 : 0;
}
