// qmc-worm: continuous-time worm QMC (plain worm, transverse-field nodes, pyrochlore hexagon moves; qmc/worm.hpp), with
// three drivers over the temperatures:
//   default      every temperature is an independent chain (slot k: RNG stream (stream << 20) + k), in parallel over
//                threads, bit-identical for any thread count;
//   anneal=1     one chain through the temperatures from the hottest to the coldest, thermalized and measured at each
//                (eta reset and tuned again at every temperature);
//   pt=1         replica exchange (qmc/pt.hpp): after every sweep, neighbouring temperatures swap configurations
//                (Z sector only); pt_feedback=<n> runs n feedback iterations of the temperature ladder (Katzgraber,
//                Trebst, Huse and Troyer 2006) in the first half of the thermalization (end points fixed).
//
//   model=pyrochlore: H = Jzz sum S^z S^z - Jpm sum (S+S- + h.c.) - h sum S^z - lam sum (S+ + S-)  (Jpm >= 0, lam >= 0)
//   model=xxz:        H = Jz sum S^z S^z + Jxy sum (S^x S^x + S^y S^y) - h sum S^z - lam sum (S+ + S-) on neighbour
//                     shell `shell` of any lattice; bc=open drops the boundary bond of a chain (L >= 3)
//   field=x,y,z (model=pyrochlore): the field term becomes -h sum_i (n.z_i) S^z_i, n = field/|field|, z_i the local
//                     axes, and the transverse term - sum_i Delta_i S^x_i (Delta_i = 2 lam, or per site, below), as
//                     qmc-tfim, plus the hop term: H = Jzz sum S^z S^z - Jpm sum (S+S- + h.c.) - h sum (n.z_i) S^z_i
//                     - sum Delta_i S^x_i. thermo.csv then also has Mn = (4/N) sum_i (n.z_i) <S^z_i> (per tetrahedron,
//                     saturation 1; qmc-tfim's M), dMndT, chin = dMn/dh and Sz<g> (<S^z> per site of sublattice g),
//                     from time-averaged S^z at 4 fixed points per sweep (qmc/worm.hpp)
//   per-site transverse fields: dist=delta|halflorentz|gauss|box (value; W, cutoff; mean, sigma; lo, hi) with
//                     disorder_seed and realization (the draw of qmc-tfim: Rng(disorder_seed, realization)), or
//                     delta_file=<one Delta_i per line>: H gets - sum_i Delta_i S^x_i (lam_i = Delta_i / 2) in place of
//                     lam (both models); disorder.json records the Delta_i. Delta_i >= 0 with Jpm >= 0 is sign-free.
//   lineflip=<p>      after each Z-sector update, with probability p, flip the world line of a random kink-free site
//                     (Metropolis; qmc/worm.hpp). auto (default) = 1 with field= or per-site Delta_i, 0 otherwise:
//                     a direct move for a site with Delta_i = 0 at Jpm = 0 (the worm reaches it only by wrapping).
//   fieldmove=<r>     after each Z-sector update, r local field-node moves on average (pair insert, pair remove, node
//                     shift; qmc/worm.hpp). auto (default) = 1 with field= or per-site Delta_i (if any Delta_i > 0 or
//                     lam > 0), 0 otherwise. Without them, many field nodes (large Delta_i / T) relax very slowly.
//
//   qmc-worm [config=<file.toml>] model=pyrochlore cluster=pyrochlore:L=1 Jpm=0.04 lam=0 T=0.1,0.05 (or Tmin, Tmax, nT)
//            steps=<worm updates per sweep, default N> therm=<sweeps> sweeps=<sweeps> bin=<sweeps per bin> seed=1
//            stream=0 out=runs/x [eta=1] [hex=0] [init=auto|ice|random|ordered] [anneal=1 | pt=1 [pt_feedback=0]]
//            [check=<sweeps>] [threads=1] [ckpt_every=10] [stop_after=<sweeps>] [resume=1] [allow_dirty=1]
// eta: the worm weight starts at eta * E_scale / (beta N) (E_scale = max |J|, t, lam) and is tuned toward
// P(G)/P(Z) = 1 in windows of therm/40 sweeps during the first half of the thermalization. hex: after each
// Z-sector step, a hexagon move with this probability (pyrochlore). init=auto: a random ice state for the
// pyrochlore (IceSampler, 100 loop sweeps), random spins otherwise; init=ordered starts from the ordered ice state
// (no flippable hexagon; such starts can freeze at low T) and is flagged ordered-start. check=<k>: the structural
// self-test (Worm::check) every k sweeps; a failure stops the run with exit code 2.
// Output folder (never overwritten, never appended to): manifest.json, bins.jsonl (raw per-sweep observables
// <obs>@<slot>, WormTables::obs_names), summary.csv, thermo.csv (one row per T: E, C, X = <sum (S+ + S-)>/N, events
// per site, P(G), M, q0, the group-pair Green's functions G<a>_<b> and for the pyrochlore Gs, Gc, chiE, chi111; mean
// and 32-block jackknife error over the bins; flags), worm.csv (eta, acceptance rates, hexagon moves, steps/s),
// pt.csv (pt=1: swap rates, flow fraction, round trips), checkpoint/.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <map>
#include <set>
#include <sstream>

#ifdef _OPENMP
#include <omp.h>
#endif

#include "qmc/cli.hpp"
#include "qmc/config.hpp"
#include "qmc/io.hpp"
#include "qmc/jackknife.hpp"
#include "qmc/pt.hpp"
#include "qmc/slots.hpp"
#include "qmc/sse_ising.hpp"
#include "qmc/sse_xxz.hpp"
#include "qmc/worm.hpp"

using namespace qmc;

static std::vector<double> parse_list(const std::string& s) {
    std::vector<double> v;
    std::stringstream ss(s);
    std::string x;
    while (std::getline(ss, x, ',')) if (!x.empty()) v.push_back(std::stod(x));
    return v;
}

// value over all bins and delete-a-block jackknife error (<= 32 blocks; qmc/jackknife.hpp). Before the fix (a07e8b3 and
// earlier) the last nb % 32 bins were dropped from both.
template <class F>
static std::pair<double, double> jackknife(const std::vector<std::vector<double>>& bins, F f) {
    return qmc::block_jackknife(bins, f, 32);
}

static void put_worm(Checkpoint& c, const std::string& p, const Worm& w) {
    c.put(p + "nd", w.nd.data(), w.nd.size());
    c.put_vec(p + "freel", w.freel); c.put_vec(p + "first", w.first); c.put_vec(p + "cnt", w.cnt);
    c.put_vec(p + "fidx", w.fidx); c.put_vec(p + "flist", w.flist); c.put_vec(p + "fl0", w.fl[0]); c.put_vec(p + "fl1", w.fl[1]);
    c.put_vec(p + "nempty", w.nempty); c.put_vec(p + "init_occ", w.init_occ);
    c.put_vec(p + "ints", std::vector<int64_t>{w.inG, w.head, w.tail, w.nk});
    c.put_vec(p + "dbl", std::vector<double>{w.S, w.xsum, w.eta, w.beta});
    std::vector<uint64_t> st;
    for (int k = 0; k < 8; ++k) { st.push_back(w.att[k]); st.push_back(w.acc[k]); }
    for (int k = 0; k < 3; ++k) { st.push_back(w.hatt[k]); st.push_back(w.hacc[k]); st.push_back(w.hblk[k]); }
    c.put_vec(p + "stats", st);
    if (w.lineflip_rate > 0) c.put_vec(p + "lstats", std::vector<uint64_t>{w.latt, w.lacc, w.lblk});
    if (w.fieldmove_rate > 0)
        c.put_vec(p + "fstats", std::vector<uint64_t>{w.fatt[0], w.facc[0], w.fatt[1], w.facc[1], w.fatt[2], w.facc[2]});
}

static void get_worm(const Checkpoint& c, const std::string& p, Worm& w) {
    w.nd = c.get_vec<Worm::Node>(p + "nd");
    w.freel = c.get_vec<int>(p + "freel"); w.first = c.get_vec<int>(p + "first"); w.cnt = c.get_vec<int>(p + "cnt");
    w.fidx = c.get_vec<int>(p + "fidx"); w.flist = c.get_vec<int>(p + "flist");
    w.fl[0] = c.get_vec<int>(p + "fl0"); w.fl[1] = c.get_vec<int>(p + "fl1");
    w.nempty = c.get_vec<uint8_t>(p + "nempty"); w.init_occ = c.get_vec<uint8_t>(p + "init_occ");
    const auto I = c.get_vec<int64_t>(p + "ints");
    w.inG = I.at(0) != 0; w.head = (int)I.at(1); w.tail = (int)I.at(2); w.nk = I.at(3);
    const auto D = c.get_vec<double>(p + "dbl");
    w.beta = D.at(3);
    w.set_beta(D.at(3));            // hexagon scales for this beta (times unchanged: ratio 1)
    w.S = D.at(0); w.xsum = D.at(1); w.eta = D.at(2);
    const auto st = c.get_vec<uint64_t>(p + "stats");
    for (int k = 0; k < 8; ++k) { w.att[k] = st.at(2 * k); w.acc[k] = st.at(2 * k + 1); }
    for (int k = 0; k < 3; ++k) { w.hatt[k] = st.at(16 + 3 * k); w.hacc[k] = st.at(17 + 3 * k); w.hblk[k] = st.at(18 + 3 * k); }
    if (w.lineflip_rate > 0) {
        const auto ls = c.get_vec<uint64_t>(p + "lstats");
        w.latt = ls.at(0); w.lacc = ls.at(1); w.lblk = ls.at(2);
    }
    if (w.fieldmove_rate > 0) {
        const auto fs = c.get_vec<uint64_t>(p + "fstats");
        for (int k = 0; k < 3; ++k) { w.fatt[k] = fs.at(2 * k); w.facc[k] = fs.at(2 * k + 1); }
    }
}

int main(int argc, char** argv) {
    const std::vector<OptSpec> spec = {
        {"config", "", "flat TOML file with any of these keys (the command line overrides it)"},
        {"model", "pyrochlore", "pyrochlore | xxz"},
        {"cluster", "pyrochlore:L=1", "lattice and size: pyrochlore:L=2, chain:L=32, square:L=8, <lattice>:M=..."},
        {"shell", "1", "model=xxz: neighbour shell of the bonds"},
        {"Jz", "1", "model=xxz: S^z S^z coupling (energy unit of the run)"},
        {"Jxy", "1", "model=xxz: S^x S^x + S^y S^y coupling"},
        {"h", "0", "longitudinal field, -h sum S^z"},
        {"lam", "0", "transverse field, -lam sum (S+ + S-) (lam >= 0)"},
        {"field", "", "model=pyrochlore: field direction n (cubic axes, e.g. 1,1,1): -h sum (n.z_i) S^z_i in the local frames, "
                      "and Mn, dMndT, chin, Sz<g> in thermo.csv (empty: -h sum S^z_i)"},
        {"dist", "", "per-site transverse fields Delta_i, - sum Delta_i S^x_i in place of lam: delta (value) | halflorentz "
                     "(W, cutoff) | gauss (mean, sigma) | box (lo, hi); empty = none"},
        {"W", "1", "dist=halflorentz: half width"},
        {"cutoff", "0", "dist=halflorentz: largest Delta (> 0)"},
        {"mean", "0", "dist=gauss: mean"},
        {"sigma", "1", "dist=gauss: standard deviation"},
        {"lo", "0", "dist=box: lower end"},
        {"hi", "1", "dist=box: upper end"},
        {"value", "0", "dist=delta: Delta of every site"},
        {"delta_file", "", "file with one Delta_i per line (overrides dist)"},
        {"disorder_seed", "1", "seed of the disorder draw"},
        {"realization", "0", "disorder realization (stream of the disorder draw)"},
        {"lineflip", "auto", "probability of a world-line flip of a random kink-free site after each Z-sector update "
                             "(auto: 1 with field= or per-site Delta_i, else 0)"},
        {"fieldmove", "auto", "local field-node moves (pair insert, pair remove, shift) per Z-sector update, >= 0 "
                              "(auto: 1 with field= or per-site Delta_i if the model has a transverse field, else 0)"},
        {"Jzz", "1", "model=pyrochlore: S^z S^z coupling"},
        {"Jpm", "0.04", "model=pyrochlore: -Jpm (S+S- + h.c.); Jpm >= 0 is sign-free"},
        {"bc", "periodic", "periodic | open (model=xxz chain: drops the boundary bond)"},
        {"gauge", "auto", "auto (sublattice gauge for bipartite antiferromagnets) | none"},
        {"init", "auto", "auto | ice | random | ordered (ordered ice state: can freeze; flagged)"},
        {"T", "", "temperatures, comma-separated (same unit as the couplings, k_B = 1)"},
        {"Tmin", "0", "with Tmax, nT: nT temperatures spaced geometrically (instead of T)"},
        {"Tmax", "0", "highest temperature of the geometric grid"},
        {"nT", "0", "number of temperatures of the geometric grid"},
        {"steps", "0", "worm updates per sweep (0 = N, the number of sites)"},
        {"sweeps", "10000", "measurement sweeps per temperature"},
        {"therm", "1000", "thermalization sweeps per temperature (not measured)"},
        {"bin", "100", "sweeps per bin of bins.jsonl (errors come from the bins)"},
        {"seed", "1", "master seed of the random number streams"},
        {"stream", "0", "stream id: runs with the same seed and different streams are independent"},
        {"out", "", "run folder to create (required; never overwritten)"},
        {"threads", "1", "OpenMP threads (over temperatures / replicas); output identical for any count"},
        {"ckpt_every", "10", "write a checkpoint every this many bins"},
        {"stop_after", "0", "stop after this many sweeps, thermalization included, with a checkpoint (0 = run to the end)"},
        {"resume", "0", "1 = continue the run folder `out` from its checkpoint"},
        {"allow_dirty", "0", "1 = allow a build with uncommitted changes (outputs flagged dirty)"},
        {"eta", "1", "initial worm weight, in units of E_scale / (beta N); tuned during thermalization"},
        {"hex", "0", "pyrochlore: probability of a hexagon ring-flip move after each Z-sector update"},
        {"anneal", "0", "1 = one chain through the temperatures from the hottest down"},
        {"pt", "0", "1 = replica exchange between neighbouring temperatures after every sweep"},
        {"pt_feedback", "0", "pt=1: feedback iterations of the temperature ladder (0-20)"},
        {"check", "0", "run the structural self-test every this many sweeps (0 = never)"}};
    const std::string usage =
        "qmc-worm: continuous-time worm QMC for spin-1/2 models with S^z S^z, hopping, longitudinal and transverse\n"
        "fields (pyrochlore hexagon moves optional), over independent temperatures, an anneal, or replica exchange.\n"
        "Writes manifest.json, bins.jsonl, summary.csv, thermo.csv (E, C, X, G, ... per site with errors), worm.csv\n"
        "(and pt.csv) into out=<folder>.\n"
        "  qmc-worm model=pyrochlore cluster=pyrochlore:L=2 Jpm=0.04 T=0.1,0.05 sweeps=10000 therm=1000 seed=1 out=runs/x";
    std::map<std::string, std::string> a, cli;
    if (const int rc = parse_command_line(argc, argv, "qmc-worm", usage, spec, a, cli); rc >= 0) return rc;
    const std::vector<OptSpec>& opts = spec;
    try {
        std::cout << build_line("qmc-worm") << std::endl;
        apply_config_and_command_line(a, cli, spec);
        if (a["out"].empty()) throw std::runtime_error("out=<run folder> is required");
        const Cluster cl = Cluster::named(a["cluster"]);
        const int N = cl.n;
        const uint64_t seed = std::stoull(a["seed"]), stream = std::stoull(a["stream"]);
        const int64_t sweeps = std::stoll(a["sweeps"]), therm = std::stoll(a["therm"]), stop_after = std::stoll(a["stop_after"]);
        const int64_t steps = std::stoll(a["steps"]) > 0 ? std::stoll(a["steps"]) : N;
        const int bl = std::stoi(a["bin"]), ckpt_every = std::max(1, std::stoi(a["ckpt_every"])), threads = std::max(1, std::stoi(a["threads"]));
        const int64_t check_every = std::stoll(a["check"]);
        const bool resume = a["resume"] == "1", anneal = a["anneal"] == "1", pt = a["pt"] == "1";
        const int pt_feedback = std::stoi(a["pt_feedback"]);
        const double etac = std::stod(a["eta"]), hexr = std::stod(a["hex"]);
        if (anneal && pt) throw std::runtime_error("anneal=1 and pt=1 exclude each other");
        if (pt_feedback && !pt) throw std::runtime_error("pt_feedback needs pt=1");
        if (pt_feedback < 0 || pt_feedback > 20) throw std::runtime_error("pt_feedback: 0..20 iterations");
        if (!(etac > 0)) throw std::runtime_error("eta must be > 0");
        if (hexr < 0 || hexr > 1) throw std::runtime_error("hex: a probability in [0, 1]");
        if (therm < 0 || sweeps < 1 || bl < 1) throw std::runtime_error("therm >= 0, sweeps >= 1, bin >= 1");

        std::vector<double> Ts = parse_list(a["T"]);
        if (Ts.empty()) {
            const double t0 = std::stod(a["Tmin"]), t1 = std::stod(a["Tmax"]);
            const int nT = std::stoi(a["nT"]);
            if (!(t0 > 0) || !(t1 >= t0) || nT < 1) throw std::runtime_error("give T=a,b,... or Tmin, Tmax, nT");
            for (int k = 0; k < nT; ++k) Ts.push_back(nT == 1 ? t0 : t0 * std::pow(t1 / t0, double(k) / (nT - 1)));
        }
        std::sort(Ts.begin(), Ts.end());
        for (size_t k = 0; k < Ts.size(); ++k)
            if (!(Ts[k] > 0) || (k && Ts[k] == Ts[k - 1])) throw std::runtime_error("temperatures must be positive and distinct");
        const int nT = (int)Ts.size();
        if (pt && nT < 2) throw std::runtime_error("pt=1 needs at least two temperatures");
        const std::vector<double> Treq = Ts;

        Model model(N);
        const double lam = std::stod(a["lam"]);
        // field direction and per-site transverse fields (opt-in: without these keys the model is the one above)
        const bool fieldmode = !a["field"].empty();
        const bool disorder = !a["delta_file"].empty() || !a["dist"].empty();
        std::array<double, 3> fdir{0, 0, 0};
        if (fieldmode) {
            const auto fv = parse_list(a["field"]);
            if (fv.size() != 3 || !(std::abs(fv[0]) + std::abs(fv[1]) + std::abs(fv[2]) > 0))
                throw std::runtime_error("field=x,y,z: a nonzero direction in cubic axes");
            if (a["model"] != "pyrochlore") throw std::runtime_error("field= needs model=pyrochlore (local z axes)");
            fdir = {fv[0], fv[1], fv[2]};
        }
        DisorderSpec ds;
        ds.dist = a["dist"]; ds.W = std::stod(a["W"]); ds.cutoff = std::stod(a["cutoff"]); ds.mean = std::stod(a["mean"]);
        ds.sigma = std::stod(a["sigma"]); ds.lo = std::stod(a["lo"]); ds.hi = std::stod(a["hi"]); ds.value = std::stod(a["value"]);
        const uint64_t dseed = std::stoull(a["disorder_seed"]), real = std::stoull(a["realization"]);
        std::vector<double> delta;
        if (disorder) {
            if (lam != 0) throw std::runtime_error("lam and per-site Delta_i (dist= or delta_file=) exclude each other");
            if (!a["delta_file"].empty()) {
                std::ifstream in(a["delta_file"]);
                if (!in) throw std::runtime_error("cannot read delta_file " + a["delta_file"]);
                double x;
                while (in >> x) delta.push_back(x);
                if (!in.eof()) throw std::runtime_error("delta_file: not a list of numbers");
                if ((int)delta.size() != N) throw std::runtime_error("delta_file must hold one Delta per site (" + std::to_string(N) + ")");
            } else delta = draw_disorder(ds, N, dseed, real);
            for (double d : delta) if (!std::isfinite(d)) throw std::runtime_error("Delta_i must be finite");
        }
        auto add_hx = [&](Model& m) {
            std::vector<std::vector<int>> s;
            std::vector<double> amp;
            for (int i = 0; i < N; ++i) { s.push_back({i}); amp.push_back(delta[i] / 2); }
            m.add("hx", s, amp);
        };
        if (a["model"] == "pyrochlore") {
            const double Jzz = std::stod(a["Jzz"]), Jpm = std::stod(a["Jpm"]), h = std::stod(a["h"]);
            if (fieldmode) {
                model = pyrochlore_rtfim(cl, Jzz, h, fdir, disorder ? delta : std::vector<double>(N, 2 * lam));
                if (Jpm != 0) {
                    std::vector<std::vector<int>> b;
                    for (const Term& t : model.terms) if (t.kind == "zz") b = t.sites;
                    model.add("hop", b, std::vector<double>(b.size(), Jpm));
                }
            } else {
                model = pyrochlore_xxz(cl, Jzz, Jpm, h, disorder ? 0.0 : lam);
                if (disorder) add_hx(model);
            }
        } else if (a["model"] == "xxz") {
            model = xxz(cl, std::stoi(a["shell"]), std::stod(a["Jz"]), std::stod(a["Jxy"]), std::stod(a["h"]));
            if (disorder) add_hx(model);
            else if (lam != 0) {
                std::vector<std::vector<int>> s;
                for (int i = 0; i < N; ++i) s.push_back({i});
                model.add("hx", s, std::vector<double>(N, lam));
            }
        } else throw std::runtime_error("model=pyrochlore|xxz");
        double lfr = 0.0;
        if (a["lineflip"] == "auto") lfr = (fieldmode || disorder) ? 1.0 : 0.0;
        else lfr = std::stod(a["lineflip"]);
        if (!(lfr >= 0 && lfr <= 1)) throw std::runtime_error("lineflip: auto or a probability in [0, 1]");
        double fmr = 0.0;
        if (a["fieldmove"] == "auto") {
            bool anyfield = lam != 0;
            for (double d : delta) anyfield = anyfield || d != 0;
            fmr = ((fieldmode || disorder) && anyfield) ? 1.0 : 0.0;
        } else fmr = std::stod(a["fieldmove"]);
        if (!(fmr >= 0 && fmr <= 64)) throw std::runtime_error("fieldmove: auto or a rate in [0, 64]");
        if (a["bc"] == "open") {
            if (cl.uc.name != "chain" || N < 3) throw std::runtime_error("bc=open: chains with L >= 3 only");
            for (auto& t : model.terms) {
                if (t.kind != "zz" && t.kind != "hop") continue;
                Term k{t.kind, {}, {}};
                for (size_t o = 0; o < t.sites.size(); ++o)
                    if (std::abs(t.sites[o][0] - t.sites[o][1]) == 1) { k.sites.push_back(t.sites[o]); k.amp.push_back(t.amp[o]); }
                t = k;
            }
        } else if (a["bc"] != "periodic") throw std::runtime_error("bc=periodic|open");
        if (a["gauge"] == "auto") {
            if (!model.is_sign_free() && !find_gauge(model))
                throw std::runtime_error("sign problem: the hop signs are frustrated, so no gauge makes this model sign-free (the worm refuses it)");
        } else if (a["gauge"] != "none") throw std::runtime_error("gauge=auto|none");
        WormSpec wspec = worm_spec(cl, hexr > 0);
        if (fieldmode) {   // Mn = (4/N) sum_i (n.z_i) S^z_i, the weights of the field term
            const double fn = std::sqrt(fdir[0] * fdir[0] + fdir[1] * fdir[1] + fdir[2] * fdir[2]);
            wspec.mw.resize(N);
            for (int i = 0; i < N; ++i) {
                const auto z = pyrochlore_local_z(cl.sub[i]);
                wspec.mw[i] = (fdir[0] * z[0] + fdir[1] * z[1] + fdir[2] * z[2]) / fn;
            }
            wspec.mnorm = N / 4.0;
        }
        const WormSpec& spec = wspec;
        const WormTables tab(model, spec);
        if (hexr > 0 && spec.hexes.empty()) throw std::runtime_error("hex > 0 needs a pyrochlore cluster with usable hexagons");
        if (hexr > 0 && !(tab.hex_t > 0)) throw std::runtime_error("hex > 0 needs a uniform hop amplitude on the hexagons");
        const auto names = tab.obs_names();
        auto idx = [&](const std::string& nm) { return int(std::find(names.begin(), names.end(), nm) - names.begin()); };
        // raw observable indices; Worm::sample writes them in this order
        const int nobs = (int)names.size(), iZ = idx("Z"), ieZ = idx("eZ"), ie2Z = idx("e2Z"), ikZ = idx("kZ"), ixZ = idx("xZ"),
                  iM = idx("M"), iq0 = idx("q0"), ig0 = idx("gZ" + spec.group_names[0] + "_" + spec.group_names[0]);
        if (iZ != 0 || ieZ != 1 || ie2Z != 2 || ikZ != 3 || ixZ != 4 || iM != 5 || iq0 != 7 || ig0 != 8) throw std::logic_error("worm observable order");
        const int ng = tab.ngroup;
        const bool pm = !spec.mw.empty();          // projected magnetization (field=)
        const int iZm = idx("Zm"), iMnZ = idx("MnZ"), iMn2Z = idx("Mn2Z"), iEmZ = idx("EmZ"), iMnEZ = idx("MnEZ"),
                  iSzZ = idx("Sz" + spec.group_names[0] + "Z");
        if (pm && (iZm != 8 + ng * ng || iMnZ != iZm + 1 || iMn2Z != iZm + 2 || iEmZ != iZm + 3 || iMnEZ != iZm + 4 ||
                   iSzZ != iZm + 5 || nobs != iZm + 5 + ng))
            throw std::logic_error("worm observable order (projected magnetization)");
        std::cout << tab.summary() << "\n";

        RunFolder rf(a["out"], resume, a["allow_dirty"] == "1");
        // keys added with the field / per-site Delta options enter the checkpoint hash only when set, so a run without
        // them hashes as before
        const std::set<std::string> later = {"field", "dist", "W", "cutoff", "mean", "sigma", "lo", "hi", "value",
                                             "delta_file", "disorder_seed", "realization", "lineflip", "fieldmove"};
        auto at_default = [&](const std::string& k) {
            for (const auto& o : opts) if (o.key == k) return a.at(k) == o.dflt;
            return false;
        };
        std::string cfg;
        for (auto& [k, v] : a)
            if (k != "resume" && k != "stop_after" && k != "threads" && k != "allow_dirty" && k != "ckpt_every" && k != "config" &&
                !(later.count(k) && at_default(k)))
                cfg += k + "=" + v + "\n";
        const uint64_t cfg_hash = Checkpoint::fnv(cfg + model.canonical());

        // replicas (objects) and slots: anneal 1 object walking the slots from hot to cold; otherwise one object per slot
        const int nobj = anneal ? 1 : nT;
        Slots<Worm> W;         // per replica, each on its own cache lines (qmc/slots.hpp)
        Slots<Rng> rng;
        for (int o = 0; o < nobj; ++o) {
            W.emplace_back(tab, 1.0 / (anneal ? Ts.back() : Ts[o]));
            W.back().hex_rate = hexr;
            W.back().lineflip_rate = lfr;
            W.back().fieldmove_rate = fmr;
            rng.emplace_back(seed, (stream << 20) + o);
        }
        Rng ptrng(seed, (stream << 20) + ((1u << 20) - 1));
        PtDriver drv;
        drv.init(pt ? nT : 1);
        std::vector<double> eta_slot(nT), wz(nT, 0.0), wg(nT, 0.0);
        for (int k = 0; k < nT; ++k) eta_slot[k] = etac * tab.escale / (N / Ts[k]);
        std::vector<std::vector<Observable>> obs(nT);
        for (auto& v : obs) for (auto& nm : names) v.emplace_back(nm, bl);
        std::vector<std::vector<std::vector<double>>> allbins(nT);
        std::vector<double> el_slot(nT, 0.0);
        std::vector<uint64_t> sw_slot(nT, 0);
        // anneal: the one chain's move counters, kept per temperature when it leaves that temperature (they are reset
        // when it arrives)
        constexpr int NSTAT = 25;
        std::vector<uint64_t> slot_stats(size_t(nT) * NSTAT, 0), slot_lstats(size_t(nT) * 3, 0), slot_fstats(size_t(nT) * 6, 0);
        auto keep_stats = [&](int k, const Worm& w) {
            uint64_t* q = &slot_stats[size_t(k) * NSTAT];
            for (int m = 0; m < 8; ++m) { q[m] = w.att[m]; q[8 + m] = w.acc[m]; }
            for (int m = 0; m < 3; ++m) { q[16 + m] = w.hatt[m]; q[19 + m] = w.hacc[m]; q[22 + m] = w.hblk[m]; }
            uint64_t* l = &slot_lstats[size_t(k) * 3];
            l[0] = w.latt; l[1] = w.lacc; l[2] = w.lblk;
            uint64_t* f = &slot_fstats[size_t(k) * 6];
            for (int m = 0; m < 3; ++m) { f[2 * m] = w.fatt[m]; f[2 * m + 1] = w.facc[m]; }
        };
        int64_t step = 0;
        uint64_t bins_written = 0;
        const int64_t per_T = therm + sweeps;
        const int64_t total = anneal ? per_T * nT : per_T;
        // feedback iterations: rounds [fb_lo[i], fb_hi[i]) in the first half of the thermalization, doubling lengths
        std::vector<int64_t> fb_end;
        if (pt_feedback > 0) {
            const double H = therm / 2.0, unit = H / (std::pow(2.0, pt_feedback) - 1.0);
            double acc_len = 0;
            for (int i = 0; i < pt_feedback; ++i) { acc_len += unit * std::pow(2.0, i); fb_end.push_back(std::max<int64_t>(1, (int64_t)std::llround(acc_len))); }
        }
        std::string init = a["init"];
        if (init == "auto") init = cl.is_pyrochlore() ? "ice" : "random";
        if (init != "ice" && init != "random" && init != "ordered") throw std::runtime_error("init=auto|ice|random|ordered");
        if ((init == "ice" || init == "ordered") && !cl.is_pyrochlore()) throw std::runtime_error("init=" + init + " needs a pyrochlore cluster");

        const auto ck = rf.dir / "checkpoint" / "state.bin";
        // start-state record (pyrochlore): overlap of replica 0's start with the ordered ice state and its number
        // of flippable hexagons (0 for the ordered state, which can freeze)
        std::string start_json;
        auto start_record = [&]() {
            if (!cl.is_pyrochlore()) return;
            double ov = 0;
            for (int i = 0; i < N; ++i) ov += (2 * W[0].init_occ[i] - 1) * spec.ordered[i];
            IceSampler is(cl);
            for (int i = 0; i < N; ++i) is.spins[i] = W[0].init_occ[i] ? 1 : -1;
            std::vector<Loop> hx;
            for (const Loop& L : cl.loops(6)) if (L.type == 0) hx.push_back(L);
            start_json = ", \"start\": {\"overlap_with_ordered\": " + json_num(ov / N) + ", \"ice\": " + (is.is_ice() ? "true" : "false") +
                         ", \"flippable_hexagons\": " + std::to_string(is.n_flippable_hexagons(hx)) + "}";
        };
        auto unflat = [](const std::vector<double>& flat, size_t w, std::vector<std::vector<double>>& out) {
            out.clear();
            if (w) for (size_t b = 0; b + w <= flat.size(); b += w) out.emplace_back(flat.begin() + b, flat.begin() + b + w);
        };
        if (resume) {
            Checkpoint c = Checkpoint::load(ck);
            if (c.get_val<uint64_t>("cfg_hash") != cfg_hash) throw std::runtime_error("resume: the options or the model differ from the checkpoint");
            for (int o = 0; o < nobj; ++o) {
                const std::string p = "w" + std::to_string(o) + ".";
                c.get_rng(p + "rng", rng[o]);
                get_worm(c, p, W[o]);
            }
            for (int k = 0; k < nT; ++k) {
                const std::string p = "s" + std::to_string(k) + ".";
                for (auto& x : obs[k]) c.get_obs(p + x.name, x);
                unflat(c.get_vec<double>(p + "bins"), nobs, allbins[k]);
            }
            Ts = c.get_vec<double>("Ts");
            eta_slot = c.get_vec<double>("eta_slot"); wz = c.get_vec<double>("wz"); wg = c.get_vec<double>("wg");
            el_slot = c.get_vec<double>("el_slot"); sw_slot = c.get_vec<uint64_t>("sw_slot");
            slot_stats = c.get_vec<uint64_t>("slot_stats");
            if (lfr > 0) slot_lstats = c.get_vec<uint64_t>("slot_lstats");
            if (fmr > 0) slot_fstats = c.get_vec<uint64_t>("slot_fstats");
            c.get_rng("ptrng", ptrng);
            if (pt) drv.get(c, "pt.");
            step = c.get_val<int64_t>("step");
            bins_written = c.get_val<uint64_t>("bins_written");
            rf.truncate_bins(bins_written);
        } else {
            for (int o = 0; o < nobj; ++o) {
                std::vector<uint8_t> occ(N);
                if (init == "ice") {
                    IceSampler is(cl);
                    is.set_ordered();
                    is.sample(rng[o], 100);
                    for (int i = 0; i < N; ++i) occ[i] = is.spins[i] > 0;
                } else if (init == "ordered") {
                    for (int i = 0; i < N; ++i) occ[i] = spec.ordered[i] > 0;
                } else {
                    for (int i = 0; i < N; ++i) occ[i] = (uint8_t)(rng[o]() >> 63);
                }
                W[o].init(occ);
                W[o].eta = eta_slot[anneal ? nT - 1 : o];
            }
            if (disorder) {   // same layout as qmc-tfim's disorder.json
                std::ostringstream d;
                d << "{\"dist\": " << json_str(ds.dist) << ", \"W\": " << json_num(ds.W) << ", \"cutoff\": " << json_num(ds.cutoff)
                  << ", \"mean\": " << json_num(ds.mean) << ", \"sigma\": " << json_num(ds.sigma) << ", \"lo\": " << json_num(ds.lo)
                  << ", \"hi\": " << json_num(ds.hi) << ", \"value\": " << json_num(ds.value) << ", \"delta_file\": "
                  << json_str(a["delta_file"]) << ", \"disorder_seed\": " << dseed << ", \"realization\": " << real << ", \"delta\": [";
                for (int i = 0; i < N; ++i) d << (i ? ", " : "") << json_num(delta[i]);
                d << "]}\n";
                RunFolder::write_atomic(rf.dir / "disorder.json", d.str());
            }
        }
        start_record();
        auto write_manifest = [&](const std::string& tail) {
            std::ostringstream man;
            man << "{\"program\": \"qmc-worm\", \"build\": " << build_json() << ", \"rng\": {\"algorithm\": " << json_str(rng_name())
                << ", \"master_seed\": " << seed << ", \"stream\": " << stream
                << ", \"slot_streams\": \"(stream << 20) + replica\", \"pt_stream\": \"(stream << 20) + 2^20 - 1\"}, \"config\": {";
            bool first = true;
            for (auto& [k, v] : a) { man << (first ? "" : ", ") << json_str(k) << ": " << json_str(v); first = false; }
            man << "}, \"mode\": " << json_str(anneal ? "anneal" : (pt ? "pt" : "independent")) << ", \"steps_per_sweep\": " << steps
                << ", \"cluster\": {\"spec\": " << json_str(a["cluster"]) << ", \"n\": " << N << "}, \"model_hash\": "
                << json_str(model.hash()) << ", \"gauge\": " << json_str(model.gauge.empty() ? "trivial" : "sublattice/sign rule")
                << ", \"engine\": " << json_str(tab.summary()) << ", \"init\": " << json_str(init) << start_json << ", \"temperatures\": [";
            for (int k = 0; k < nT; ++k) man << (k ? ", " : "") << json_num(Ts[k]);
            man << "], \"requested_temperatures\": [";
            for (int k = 0; k < nT; ++k) man << (k ? ", " : "") << json_num(Treq[k]);
            man << "], \"observables\": [";
            for (int o = 0; o < nobs; ++o) man << (o ? ", " : "") << json_str(names[o]);
            man << "], \"units\": \"raw per-sweep sums over the steps of a sweep divided by the steps (WormTables::obs_names); "
                   "thermo.csv: E, C, X, k, M, G<a>_<b>, Gs, Gc, chiE, chi111 per site; G_ij = int_0^beta <S+_i(tau) S-_j + "
                   "S-_i(tau) S+_j> dtau; X = sum (S+ + S-)" << (pm ? "; Mn = (4/N) sum (n.z_i) S^z_i per tetrahedron, "
                   "chin = dMn/dh, dMndT, Sz<g> per site of group g, from time averages at 4 points per sweep" : "") << "\"";
            if (fieldmode) man << ", \"field_direction\": [" << json_num(fdir[0]) << ", " << json_num(fdir[1]) << ", " << json_num(fdir[2]) << "]";
            if (disorder) man << ", \"disorder\": {\"realization\": " << real << ", \"source\": "
                              << json_str(a["delta_file"].empty() ? "dist=" + ds.dist : "delta_file") << "}";
            if (lfr > 0) man << ", \"lineflip\": " << json_num(lfr);
            if (fmr > 0) man << ", \"fieldmove\": " << json_num(fmr);
            man << ", \"host\": " << json_str(hostname())
                << ", \"slurm_job_id\": " << json_str(env_or("SLURM_JOB_ID", "")) << ", \"written\": " << json_str(now_iso());
            rf.write_manifest(man.str() + tail + "}\n");
        };
        write_manifest(", \"status\": \"running\"");

        auto save = [&]() {
            Checkpoint c;
            c.put_val("cfg_hash", cfg_hash);
            for (int o = 0; o < nobj; ++o) {
                const std::string p = "w" + std::to_string(o) + ".";
                c.put_rng(p + "rng", rng[o]);
                put_worm(c, p, W[o]);
            }
            for (int k = 0; k < nT; ++k) {
                const std::string p = "s" + std::to_string(k) + ".";
                for (auto& x : obs[k]) c.put_obs(p + x.name, x);
                std::vector<double> flat;
                for (auto& b : allbins[k]) flat.insert(flat.end(), b.begin(), b.end());
                c.put_vec(p + "bins", flat);
            }
            c.put_vec("Ts", Ts); c.put_vec("eta_slot", eta_slot); c.put_vec("wz", wz); c.put_vec("wg", wg);
            c.put_vec("el_slot", el_slot); c.put_vec("sw_slot", sw_slot); c.put_vec("slot_stats", slot_stats);
            if (lfr > 0) c.put_vec("slot_lstats", slot_lstats);
            if (fmr > 0) c.put_vec("slot_fstats", slot_fstats);
            c.put_rng("ptrng", ptrng);
            if (pt) drv.put(c, "pt.");
            c.put_val("step", step);
            c.put_val("bins_written", bins_written);
            c.save(ck);
        };

        const auto t_start = std::chrono::steady_clock::now();
        Slots<WormAcc> accs(nT);
        Slots<std::vector<double>> sample;
        for (int k = 0; k < nT; ++k) sample.emplace_back(nobs, 0.0);
        std::vector<char> active(nT, 0);
        const int64_t win = std::max<int64_t>(1, therm / 40);
        while (step < total) {
            // which slots run this sweep, and at which point of their thermalization / measurement
            const int aslot = anneal ? nT - 1 - (int)(step / per_T) : -1;       // anneal: hot to cold
            const int64_t within = anneal ? step % per_T : step;
            const bool measuring = within >= therm;
            if (anneal && within == 0) {
                Worm& w = W[0];
                if (std::abs(w.beta - 1.0 / Ts[aslot]) > 0) w.set_beta(1.0 / Ts[aslot]);
                eta_slot[aslot] = etac * tab.escale / (N / Ts[aslot]);
                wz[aslot] = wg[aslot] = 0;
                w.reset_stats();
            }
            if (!anneal && within == therm) for (auto& w : W) w.reset_stats();
            if (pt && within == therm) drv.reset_stats();
            for (int k = 0; k < nT; ++k) active[k] = anneal ? (k == aslot) : 1;
#pragma omp parallel for schedule(dynamic, 1) num_threads(threads)
            for (int k = 0; k < nT; ++k) {
                if (!active[k]) continue;
                const int o = anneal ? 0 : (pt ? drv.label[k] : k);
                Worm& w = W[o];
                w.eta = eta_slot[k];
                accs[k].clear(ng);
                const auto t0 = std::chrono::steady_clock::now();
                w.run(rng[o], steps, &accs[k]);
                el_slot[k] += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                sw_slot[k] += 1;
                if (measuring) w.sample(accs[k], steps, sample[k]);
            }
            // eta tuning toward P(G)/P(Z) ~ 1 (windows of therm/40, first half of the thermalization)
            if (!measuring) {
                for (int k = 0; k < nT; ++k) {
                    if (!active[k]) continue;
                    wz[k] += accs[k].nZ; wg[k] += accs[k].nG;
                    if ((within + 1) % win == 0 && within < therm / 2) {
                        const double rr = (wg[k] + 1) / (wz[k] + 1);
                        eta_slot[k] *= std::min(2.0, std::max(0.5, 1.0 / std::sqrt(rr)));
                        wz[k] = wg[k] = 0;
                    }
                }
            }
            if (pt) {
                auto lr = [&](int k) {
                    const Worm& x = W[drv.label[k]];
                    const Worm& y = W[drv.label[k + 1]];
                    if (x.inG || y.inG) return (double)NAN;
                    const double ba = x.beta, bb = y.beta;
                    return double(x.n_events() - y.n_events()) * std::log(bb / ba) + (ba - bb) * (x.S / ba - y.S / bb);
                };
                auto sw = [&](int k) {
                    Worm& x = W[drv.label[k]];
                    Worm& y = W[drv.label[k + 1]];
                    const double ba = x.beta, bb = y.beta;
                    x.set_beta(bb);
                    y.set_beta(ba);
                };
                drv.sweep(ptrng, lr, sw);
                for (size_t i = 0; i < fb_end.size(); ++i)
                    if (step + 1 == fb_end[i]) {
                        std::vector<double> Tn = Ts;
                        if (drv.feedback(Tn)) {
                            for (int k = 0; k < nT; ++k) {
                                Worm& w = W[drv.label[k]];
                                eta_slot[k] *= Tn[k] / Ts[k];          // keep eta * beta fixed
                                w.set_beta(1.0 / Tn[k]);
                            }
                            Ts = Tn;
                        }
                        std::ostringstream fb;
                        fb << "# pt feedback " << i + 1 << "/" << fb_end.size() << " at sweep " << step + 1 << ": T =";
                        for (double t : Ts) fb << " " << t;
                        std::cout << fb.str() << std::endl;
                        drv.reset_stats();
                    }
            }
            if (check_every > 0 && (step + 1) % check_every == 0)
                for (int o = 0; o < nobj; ++o) {
                    const std::string e = W[o].check();
                    if (!e.empty()) { std::cerr << "CHECK FAILED replica " << o << " sweep " << step << ": " << e << "\n"; return 2; }
                }
            if (measuring)
                for (int k = 0; k < nT; ++k)
                    if (active[k]) for (int o = 0; o < nobs; ++o) obs[k][o].add(sample[k][o]);
            ++step;
            if (anneal && step % per_T == 0) keep_stats(aslot, W[0]);
            bool new_bins = false;
            std::ostringstream line;
            int nb_ready = -1;
            for (int k = 0; k < nT; ++k) if (active[k] && !obs[k][0].done_bins.empty()) nb_ready = (int)obs[k][0].done_bins.size();
            if (measuring && nb_ready > 0) {
                for (int b = 0; b < nb_ready; ++b) {
                    line << "{\"bin\": " << bins_written++;
                    for (int k = 0; k < nT; ++k) {
                        if (!active[k]) continue;
                        std::vector<double> row(nobs);
                        for (int o = 0; o < nobs; ++o) {
                            row[o] = obs[k][o].done_bins[b];
                            line << ", \"" << names[o] << "@" << k << "\": " << json_num(row[o]);
                        }
                        allbins[k].push_back(row);
                    }
                    line << "}\n";
                }
                for (int k = 0; k < nT; ++k) if (active[k]) for (auto& x : obs[k]) x.done_bins.clear();
                rf.append_bins(line.str());
                new_bins = true;
            }
            if ((new_bins && bins_written % ckpt_every == 0) || step == therm || step == stop_after || step == total ||
                (anneal && step % per_T == 0))
                save();
            if (step == stop_after && step < total) {
                std::cout << "stopped after " << step << " sweeps (stop_after); resume=1 continues\n";
                return 0;
            }
        }
        for (int o = 0; o < nobj; ++o) {
            const std::string e = W[o].check();
            if (!e.empty()) throw std::runtime_error("self-test failed (replica " + std::to_string(o) + "): " + e);
        }

        // ------------------------------------------------------------------------------------------- output
        const std::string dirty = build_dirty() ? "dirty" : "";
        auto addflag = [](std::string& f, const std::string& x) { if (!x.empty()) f += (f.empty() ? "" : ";") + x; };
        std::ostringstream S, Th, Wc;
        S << "slot,T,observable,mean,error,error_source,tau_int,n_samples,flags\n";
        std::vector<std::string> gnames;
        for (int x = 0; x < ng; ++x)
            for (int y = 0; y < ng; ++y) gnames.push_back("G" + spec.group_names[x] + "_" + spec.group_names[y]);
        Th << "T,E,dE,C,dC,X,dX,k,dk,PG,dPG,M,dM,q0,dq0";
        for (auto& g : gnames) Th << "," << g << ",d" << g;
        if (spec.pyrochlore) Th << ",Gs,dGs,Gc,dGc,chiE,dchiE,chi111,dchi111";
        if (pm) {
            Th << ",Mn,dMn,dMndT,ddMndT,chin,dchin";
            for (int g = 0; g < ng; ++g) Th << ",Sz" << spec.group_names[g] << ",dSz" << spec.group_names[g];
        }
        Th << ",flags\n";
        Wc << "slot,T,eta_beta_N,PG,events_per_site,acc_create,acc_close,acc_shift,acc_jump,acc_unjump,acc_unpark,acc_park,"
              "hex_insert_acc,hex_insert_blk,hex_insert_att,hex_remove_acc,hex_remove_blk,hex_remove_att,hex_shift_acc,"
              "hex_shift_blk,hex_shift_att,steps_per_second" << (lfr > 0 ? ",line_flip_acc,line_flip_blk,line_flip_att" : "")
           << (fmr > 0 ? ",field_insert_acc,field_insert_att,field_remove_acc,field_remove_att,field_shift_att" : "") << "\n";
        for (int k = 0; k < nT; ++k) {
            const double beta = 1.0 / Ts[k];
            const auto& B = allbins[k];
            auto ratio = [&](int i) { return [i, iZ](const std::vector<double>& m) { return m[i] / m[iZ]; }; };
            const auto E = jackknife(B, ratio(ieZ));
            const auto C = jackknife(B, [&](const std::vector<double>& m) {
                const double e = m[ieZ] / m[iZ];
                return beta * beta * N * (m[ie2Z] / m[iZ] - e * e) - m[ikZ] / m[iZ];
            });
            const auto X = jackknife(B, ratio(ixZ));
            const auto K = jackknife(B, ratio(ikZ));
            const auto PG = jackknife(B, [&](const std::vector<double>& m) { return 1.0 - m[iZ]; });
            const auto M = jackknife(B, [&](const std::vector<double>& m) { return m[iM]; });
            const auto Q = jackknife(B, [&](const std::vector<double>& m) { return m[iq0]; });
            auto gpair = [&](int x, int y) {
                return [=](const std::vector<double>& m) { return (m[ig0 + x * ng + y] + m[ig0 + y * ng + x]) / m[iZ]; };
            };
            // projected magnetization (field=): ratios over the measurement points in the Z sector
            auto mratio = [&](int i) { return [i, iZm](const std::vector<double>& m) { return m[i] / m[iZm]; }; };
            std::string flags;
            {   // first vs second half of the bins: E (and with field= Mn) differs by > 3 sigma -> not-thermalized
                const size_t nb = B.size(), hh = nb / 2;
                if (hh >= 4) {
                    std::vector<std::vector<double>> b1(B.begin(), B.begin() + hh), b2(B.begin() + hh, B.begin() + 2 * hh);
                    const auto e1 = jackknife(b1, ratio(ieZ)), e2 = jackknife(b2, ratio(ieZ));
                    const double se = std::hypot(e1.second, e2.second);
                    bool nt = se > 0 && std::abs(e1.first - e2.first) > 3 * se;
                    if (pm) {
                        const auto m1 = jackknife(b1, mratio(iMnZ)), m2 = jackknife(b2, mratio(iMnZ));
                        const double sm = std::hypot(m1.second, m2.second);
                        nt = nt || (sm > 0 && std::abs(m1.first - m2.first) > 3 * sm);
                    }
                    if (nt) addflag(flags, "not-thermalized");
                }
            }
            if (init == "ordered") addflag(flags, "ordered-start");
            addflag(flags, dirty);
            Th << json_num(Ts[k]);
            for (auto v : {E, C, X, K, PG, M, Q}) Th << "," << json_num(v.first) << "," << json_num(v.second);
            for (int x = 0; x < ng; ++x)
                for (int y = 0; y < ng; ++y) { const auto g = jackknife(B, gpair(x, y)); Th << "," << json_num(g.first) << "," << json_num(g.second); }
            if (spec.pyrochlore) {
                auto gs = [&](const std::vector<double>& m) { double s = 0; for (int x = 0; x < 4; ++x) s += gpair(x, x)(m); return s / 4; };
                auto gc = [&](const std::vector<double>& m) {
                    double s = 0;
                    for (int x = 0; x < 4; ++x) for (int y = 0; y < 4; ++y) if (x != y) s += gpair(x, y)(m);
                    return s / 12;
                };
                const auto Gs = jackknife(B, gs), Gc = jackknife(B, gc);
                const auto cE = jackknife(B, [&](const std::vector<double>& m) { return 4 * gs(m) + 12 * gc(m); });
                const auto c1 = jackknife(B, [&](const std::vector<double>& m) { return 4.0 / 3.0 * (gs(m) - gc(m)); });
                for (auto v : {Gs, Gc, cE, c1}) Th << "," << json_num(v.first) << "," << json_num(v.second);
            }
            std::pair<double, double> Mn{NAN, NAN}, dMndT{NAN, NAN}, chin{NAN, NAN};
            if (pm) {
                // <M> = <Mbar>; dM/dT = beta^2 N (<Mbar e> - <Mbar><e>); dM/dh = beta mnorm (<Mbar^2> - <Mbar>^2)
                Mn = jackknife(B, mratio(iMnZ));
                dMndT = jackknife(B, [&](const std::vector<double>& m) {
                    const double z = m[iZm];
                    return beta * beta * N * (m[iMnEZ] / z - (m[iMnZ] / z) * (m[iEmZ] / z));
                });
                chin = jackknife(B, [&](const std::vector<double>& m) {
                    const double z = m[iZm], mm = m[iMnZ] / z;
                    return beta * spec.mnorm * (m[iMn2Z] / z - mm * mm);
                });
                for (auto v : {Mn, dMndT, chin}) Th << "," << json_num(v.first) << "," << json_num(v.second);
                for (int g = 0; g < ng; ++g) {
                    const auto sz = jackknife(B, mratio(iSzZ + g));
                    Th << "," << json_num(sz.first) << "," << json_num(sz.second);
                }
            }
            Th << "," << flags << "\n";
            for (int o = 0; o < nobs; ++o) {
                const Observable& x = obs[k][o];
                std::string f = x.plateau() ? "" : "no-plateau";
                addflag(f, dirty);
                S << k << "," << json_num(Ts[k]) << "," << x.name << "," << json_num(x.mean()) << "," << json_num(x.binned_error())
                  << ",bins," << json_num(x.tau_int()) << "," << x.count() << "," << f << "\n";
            }
            for (auto [nm, v] : {std::pair<const char*, std::pair<double, double>>{"E", E}, {"C", C}, {"X", X}})
                S << k << "," << json_num(Ts[k]) << "," << nm << "," << json_num(v.first) << "," << json_num(v.second)
                  << ",jackknife32,," << obs[k][0].count() << "," << dirty << "\n";
            if (pm)
                for (auto [nm, v] : {std::pair<const char*, std::pair<double, double>>{"Mn", Mn}, {"dMndT", dMndT}, {"chin", chin}})
                    S << k << "," << json_num(Ts[k]) << "," << nm << "," << json_num(v.first) << "," << json_num(v.second)
                      << ",jackknife32,," << obs[k][0].count() << "," << dirty << "\n";
            auto rate = [](uint64_t x, uint64_t y) { return json_num(y ? double(x) / y : NAN); };
            Wc << k << "," << json_num(Ts[k]) << "," << json_num(eta_slot[k] * N / Ts[k]) << "," << json_num(PG.first) << ","
               << json_num(K.first);
            if (anneal) {
                const uint64_t* q = &slot_stats[size_t(k) * NSTAT];
                for (int m : {0, 1, 2, 3, 4, 6, 7}) Wc << "," << rate(q[8 + m], q[m]);
                for (int m = 0; m < 3; ++m) Wc << "," << q[19 + m] << "," << q[22 + m] << "," << q[16 + m];
            } else if (!pt) {
                const Worm& w = W[k];
                for (int m : {0, 1, 2, 3, 4, 6, 7}) Wc << "," << rate(w.acc[m], w.att[m]);
                for (int m = 0; m < 3; ++m) Wc << "," << w.hacc[m] << "," << w.hblk[m] << "," << w.hatt[m];
            } else {
                for (int m = 0; m < 7 + 9; ++m) Wc << ",";   // replicas move between slots under pt: per-slot rates not kept
            }
            Wc << "," << json_num(el_slot[k] > 0 ? sw_slot[k] * double(steps) / el_slot[k] : NAN);
            if (lfr > 0) {
                if (anneal) { const uint64_t* l = &slot_lstats[size_t(k) * 3]; Wc << "," << l[1] << "," << l[2] << "," << l[0]; }
                else if (!pt) Wc << "," << W[k].lacc << "," << W[k].lblk << "," << W[k].latt;
                else Wc << ",,,";
            }
            if (fmr > 0) {
                const uint64_t* f = anneal ? &slot_fstats[size_t(k) * 6] : nullptr;
                if (anneal) Wc << "," << f[1] << "," << f[0] << "," << f[3] << "," << f[2] << "," << f[4];
                else if (!pt) { const Worm& w = W[k]; Wc << "," << w.facc[0] << "," << w.fatt[0] << "," << w.facc[1] << "," << w.fatt[1] << "," << w.fatt[2]; }
                else Wc << ",,,,,";
            }
            Wc << "\n";
        }
        RunFolder::write_atomic(rf.dir / "summary.csv", S.str());
        RunFolder::write_atomic(rf.dir / "thermo.csv", Th.str());
        RunFolder::write_atomic(rf.dir / "worm.csv", Wc.str());
        if (pt) RunFolder::write_atomic(rf.dir / "pt.csv", drv.csv(Ts));
        const double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
        double tot_steps = 0;
        for (int k = 0; k < nT; ++k) tot_steps += sw_slot[k] * double(steps);
        write_manifest(", \"status\": \"complete\", \"steps_done\": " + std::to_string(step) + ", \"elapsed_seconds\": " + json_num(el) +
                       ", \"threads\": " + std::to_string(threads) + ", \"worm_steps_per_second\": " + json_num(tot_steps / el));
        std::printf("%-11s %-14s %-10s %-12s %-10s %-12s %-8s %s\n", "T", "E", "dE", "C", "dC", "X", "PG", "flags");
        std::istringstream tr(Th.str());
        std::string ln;
        std::getline(tr, ln);
        for (int k = 0; k < nT; ++k) {
            std::getline(tr, ln);
            std::vector<std::string> f;
            std::stringstream ss(ln);
            std::string x;
            while (std::getline(ss, x, ',')) f.push_back(x);
            std::printf("%-11.6g %-14s %-10s %-12s %-10s %-12s %-8s %s\n", Ts[k], f[1].c_str(), f[2].c_str(), f[3].c_str(),
                        f[4].c_str(), f[5].c_str(), f[9].c_str(), ln.back() == ',' ? "" : f.back().c_str());
        }
        if (pt) std::printf("pt: %llu round trips in %llu measured rounds\n", (unsigned long long)drv.round_trips, (unsigned long long)(drv.rounds - drv.rounds0));
    } catch (const std::exception& e) {
        std::cerr << "qmc-worm: " << e.what() << "\n";
        return 1;
    }
    return 0;
}
