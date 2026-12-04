// qmc-sse: directed-loop SSE for U(1) spin-1/2 models (qmc/sse_xxz.hpp).
//   model=xxz (default): H = Jz sum S^z S^z + Jxy sum (S^x S^x + S^y S^y) - h sum S^z on neighbour shell `shell` of
//                        any lattice (qmc_suite.xxz); bipartite antiferromagnets get the sublattice gauge (gauge=auto)
//   model=pyrochlore:    H = Jzz sum S^z S^z - Jpm sum (S+S- + h.c.) - h sum S^z (qmc_suite.pyrochlore_xxz, lam = 0);
//                        Jpm >= 0 is the sign-free (zero-flux) side
// Models with a sign problem that no gauge removes are refused with the offending terms.
//
//   qmc-sse [config=<file.toml>] model=xxz cluster=chain:L=32 Jz=1 Jxy=1 h=0 T=0.1,0.2 (or Tmin, Tmax, nT geometric)
//           sweeps=100000 therm=10000 bin=100 seed=1 stream=0 out=runs/x [eps=auto|<value>] [threads=1]
//           [corr=auto|0|1] [gauge=auto|none] [init=random|ice] [ckpt_every=10] [stop_after=<steps>] [resume=1]
//           [allow_dirty=1]
// init=random (default): random spins and a short string that grows over the first sweeps (in effect a fast anneal);
// init=ice (pyrochlore): each slot starts from its own random ice state (IceSampler, 100 loop sweeps on the slot's
// stream, as qmc-worm does) with the string presized for its temperature (SseXxz::presize). In the spin-ice
// regime the two approach equilibrium from opposite sides (docs/sse_xxz.md), which makes a useful check.
// The config file is a flat TOML subset (qmc/config.hpp); options on the command line override it.
// Temperatures run as independent chains (slot k: RNG stream (stream << 20) + k), in parallel over threads,
// bit-identical for any thread count, and resumable from the checkpoint. pt=1 adds replica exchange
// (qmc/pt.hpp): after every sweep, neighbouring temperatures swap configurations with probability
// min(1, (beta_b / beta_a)^(n_a - n_b)) (RNG stream (stream << 20) + 2^20 - 1); pt_feedback=<n> runs n feedback
// iterations of the ladder (Katzgraber, Trebst, Huse and Troyer 2006) in the first half of the thermalization, end
// points fixed; pt.csv: swap rates, flow fraction f(T), round trips. With pt=0 (default) nothing changes.
// Output folder: manifest.json, bins.jsonl (keys <obs>@<slot>), summary.csv (long), thermo.csv (one row per T: mean
// and error of every observable, C = (<n^2>-<n>^2-<n>)/N and chiu = beta(<M2> - N<M>^2) by a jackknife over every bin
// in <= 32 blocks, flags), corr.csv (class-resolved G_ij and <S^z_i S^z_j>: class = sub_i * N + j', j' = j translated with i into cell
// 0; mean and bin error), loops.csv (loops per sweep, bounce fraction, mean loop length, aborts, cutoff),
// vertex.txt (solved vertex tables), checkpoint/.
// Environment: QMC_SSE_PROGRESS=<k> prints, every k sweeps, one line per temperature on stderr ("# progress ...": n,
// nloops, the visits of the last loop phase, mean and largest visits per loop phase and the loop lengths of those k
// sweeps as log2 bins "b:loops:visits", seconds, and the mean seconds per sweep of each phase of those k sweeps:
// t_diag diagonal update, t_grow cutoff growth, t_link vertex list and links, t_same same-link term of G, t_loop
// directed loops, t_back G sample and write-back, t_meas measurement). Diagnostics only: the run folder's files are
// the same with it.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <map>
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
#include "qmc/sse_xxz.hpp"

using namespace qmc;

static std::vector<double> parse_list(const std::string& s) {
    std::vector<double> v;
    std::stringstream ss(s);
    std::string x;
    while (std::getline(ss, x, ',')) if (!x.empty()) v.push_back(std::stod(x));
    return v;
}

// value over all bins and delete-a-block jackknife error (<= 32 blocks; qmc/jackknife.hpp). Versions before 0.1.0
// used 32 blocks of nb / 32 bins each and left out the last nb % 32 bins from the value and the error of C and
// chiu / dMdT.
template <class F>
static std::pair<double, double> jackknife(const std::vector<std::vector<double>>& bins, F f) {
    return qmc::block_jackknife(bins, f, 32);
}

int main(int argc, char** argv) {
    const std::vector<OptSpec> spec = {
        {"config", "", "flat TOML file with any of these keys (the command line overrides it)"},
        {"model", "xxz", "xxz | pyrochlore"},
        {"cluster", "chain:L=16", "lattice and size: chain:L=32, square:L=8, pyrochlore:L=2, <lattice>:M=a,b,c;d,e,f;g,h,i"},
        {"shell", "1", "model=xxz: neighbour shell of the bonds"},
        {"Jz", "1", "model=xxz: S^z S^z coupling (energy unit of the run)"},
        {"Jxy", "1", "model=xxz: S^x S^x + S^y S^y coupling"},
        {"h", "0", "longitudinal field, -h sum S^z"},
        {"Jzz", "1", "model=pyrochlore: S^z S^z coupling"},
        {"Jpm", "0.04", "model=pyrochlore: -Jpm (S+S- + h.c.); Jpm >= 0 is sign-free"},
        {"gauge", "auto", "auto (sublattice gauge for bipartite antiferromagnets) | none"},
        {"init", "random", "random | ice (pyrochlore: random ice state, string presized)"},
        {"T", "", "temperatures, comma-separated (same unit as the couplings, k_B = 1)"},
        {"Tmin", "0", "with Tmax, nT: nT temperatures spaced geometrically (instead of T)"},
        {"Tmax", "0", "highest temperature of the geometric grid"},
        {"nT", "0", "number of temperatures of the geometric grid"},
        {"sweeps", "100000", "measurement sweeps per temperature"},
        {"therm", "10000", "thermalization sweeps per temperature (not measured)"},
        {"bin", "100", "sweeps per bin of bins.jsonl (errors come from the bins)"},
        {"seed", "1", "master seed of the random number streams"},
        {"stream", "0", "stream id: runs with the same seed and different streams are independent"},
        {"out", "", "run folder to create (required; never overwritten)"},
        {"threads", "1", "OpenMP threads (over temperatures / replicas); output identical for any count"},
        {"ckpt_every", "10", "write a checkpoint every this many bins"},
        {"stop_after", "0", "stop after this many sweeps, thermalization included, with a checkpoint (0 = run to the end)"},
        {"resume", "0", "1 = continue the run folder `out` from its checkpoint"},
        {"allow_dirty", "0", "1 = allow a build with uncommitted changes (outputs flagged dirty)"},
        {"eps", "auto", "directed-loop vertex constant: auto (recommended) or a value >= 0"},
        {"corr", "auto", "S^z and Green's-function correlations per class: auto (N <= 1024) | 1 | 0"},
        {"pt", "0", "1 = replica exchange between neighbouring temperatures after every sweep"},
        {"pt_feedback", "0", "pt=1: feedback iterations of the temperature ladder (0-20)"}};
    const std::string usage =
        "qmc-sse: directed-loop stochastic series expansion for U(1) spin-1/2 models (one independent chain per\n"
        "temperature, or replica exchange with pt=1). Writes manifest.json, bins.jsonl, summary.csv, thermo.csv (E, C,\n"
        "chiu, ... per site with errors), corr.csv, loops.csv into out=<folder>.\n"
        "  qmc-sse model=xxz cluster=chain:L=32 Jz=1 Jxy=1 T=0.1,0.2 sweeps=100000 therm=10000 seed=1 out=runs/x";
    std::map<std::string, std::string> a, cli;
    if (const int rc = parse_command_line(argc, argv, "qmc-sse", usage, spec, a, cli); rc >= 0) return rc;
    try {
        std::cout << build_line("qmc-sse") << std::endl;
        apply_config_and_command_line(a, cli, spec);
        if (a["out"].empty()) throw std::runtime_error("out=<run folder> is required");
        const Cluster cl = Cluster::named(a["cluster"]);
        const int N = cl.n;
        const uint64_t seed = std::stoull(a["seed"]), stream = std::stoull(a["stream"]);
        const int64_t sweeps = std::stoll(a["sweeps"]), therm = std::stoll(a["therm"]), stop_after = std::stoll(a["stop_after"]);
        const int bl = std::stoi(a["bin"]), ckpt_every = std::max(1, std::stoi(a["ckpt_every"])), threads = std::max(1, std::stoi(a["threads"]));
        const bool resume = a["resume"] == "1", pt = a["pt"] == "1";
        const int pt_feedback = std::stoi(a["pt_feedback"]);
        if (pt_feedback && !pt) throw std::runtime_error("pt_feedback needs pt=1");
        if (pt_feedback < 0 || pt_feedback > 20) throw std::runtime_error("pt_feedback: 0..20 iterations");
        const int64_t progress = std::max<int64_t>(0, std::atoll(env_or("QMC_SSE_PROGRESS", "0").c_str()));
        const double eps = a["eps"] == "auto" ? -1.0 : std::stod(a["eps"]);
        if (a["eps"] != "auto" && eps < 0) throw std::runtime_error("eps must be auto or >= 0");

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
        std::vector<Vec3> disp;
        if (a["model"] == "xxz") {
            const int shell = std::stoi(a["shell"]);
            model = xxz(cl, shell, std::stod(a["Jz"]), std::stod(a["Jxy"]), std::stod(a["h"]));
            disp = bond_displacements(cl, shell);
        } else if (a["model"] == "pyrochlore") {
            model = pyrochlore_xxz(cl, std::stod(a["Jzz"]), std::stod(a["Jpm"]), std::stod(a["h"]), 0.0);
            disp = pyrochlore_bond_displacements(cl);
        } else throw std::runtime_error("model=xxz|pyrochlore");
        bool hop = false;
        for (auto& t : model.terms) hop = hop || t.kind == "hop";
        if (!hop) disp.clear();
        if (a["gauge"] == "auto") {
            if (!model.is_sign_free() && !find_gauge(model))
                throw std::runtime_error("sign problem: the hop signs are frustrated, so no gauge makes this model sign-free (the SSE refuses it)");
        } else if (a["gauge"] != "none") throw std::runtime_error("gauge=auto|none");
        const int max_corr = a["corr"] == "auto" ? 1024 : (a["corr"] == "1" ? 1 << 30 : 0);
        const XxzMeasure ms = xxz_measure(cl, disp, max_corr);
        const XxzTables tab(model, ms, eps);
        const auto names = tab.obs_names();
        auto idx = [&](const std::string& nm) { return int(std::find(names.begin(), names.end(), nm) - names.begin()); };
        const int nobs = (int)names.size(), iN = idx("n"), iN2 = idx("n2"), iE = idx("E"), iM = idx("M"), iM2 = idx("M2");
        const int ncls = tab.has_classes ? tab.meas.nclass : 0;
        std::cout << tab.summary() << "\n";

        RunFolder rf(a["out"], resume, a["allow_dirty"] == "1");
        std::string cfg;
        for (auto& [k, v] : a)
            if (k != "resume" && k != "stop_after" && k != "threads" && k != "allow_dirty" && k != "ckpt_every" && k != "config" &&
                !(!pt && (k == "pt" || k == "pt_feedback")))      // pt=0: the checkpoint hash without the pt keys
                cfg += k + "=" + v + "\n";
        const uint64_t cfg_hash = Checkpoint::fnv(cfg + model.canonical());

        Slots<SseXxz> R;       // per temperature, each on its own cache lines (qmc/slots.hpp)
        Slots<Rng> rng;
        for (int k = 0; k < nT; ++k) { R.emplace_back(tab, 1.0 / Ts[k]); rng.emplace_back(seed, (stream << 20) + k); }
        for (int k = 0; k < nT; ++k) R[k].timing = progress > 0;
        Slots<double> tmeas(nT);                                                          // seconds in measure + corr
        std::vector<std::vector<Observable>> obs(nT);
        for (auto& v : obs) for (auto& nm : names) v.emplace_back(nm, bl);
        std::vector<std::vector<std::vector<double>>> allbins(nT);
        Slots<std::vector<double>> cacc;                                                  // current bin sums (G, Czz)
        for (int k = 0; k < nT; ++k) cacc.emplace_back(2 * ncls, 0.0);
        std::vector<std::vector<std::vector<double>>> cbins(nT);                          // class bin means
        Slots<uint64_t> grow_meas(nT);
        Rng ptrng(seed, (stream << 20) + ((1u << 20) - 1));
        PtDriver drv;
        drv.init(pt ? nT : 1);
        std::vector<int64_t> fb_end;
        if (pt_feedback > 0) {
            const double H = therm / 2.0, unit = H / (std::pow(2.0, pt_feedback) - 1.0);
            double acc_len = 0;
            for (int i = 0; i < pt_feedback; ++i) { acc_len += unit * std::pow(2.0, i); fb_end.push_back(std::max<int64_t>(1, (int64_t)std::llround(acc_len))); }
        }
        Slots<int> cfill(nT);
        int64_t step = 0;
        uint64_t bins_written = 0;
        const auto ck = rf.dir / "checkpoint" / "state.bin";
        if (resume) {
            Checkpoint c = Checkpoint::load(ck);
            if (c.get_val<uint64_t>("cfg_hash") != cfg_hash) throw std::runtime_error("resume: the options or the model differ from the checkpoint");
            for (int k = 0; k < nT; ++k) {
                const std::string p = "s" + std::to_string(k) + ".";
                c.get_rng(p + "rng", rng[k]);
                R[k].spin = c.get_vec<uint8_t>(p + "spin");
                R[k].ops = c.get_vec<int32_t>(p + "ops");
                R[k].n = c.get_val<int64_t>(p + "n");
                R[k].nloops = c.get_val<int64_t>(p + "nloops");
                R[k].adapt = c.get_val<int>(p + "adapt") != 0;
                if (c.has(p + "adapt_state")) {                // absent in checkpoints of builds before LoopAdapt
                    const auto as = c.get_vec<double>(p + "adapt_state");
                    R[k].adapt_state.visits = as.at(0); R[k].adapt_state.opsum = as.at(1);
                    R[k].adapt_state.sweeps = (int64_t)as.at(2);
                }
                const auto st = c.get_vec<uint64_t>(p + "stats");
                R[k].grow_events = st.at(0); R[k].loops = st.at(1); R[k].loop_steps = st.at(2); R[k].bounces = st.at(3);
                R[k].aborts = st.at(4); R[k].sweeps = st.at(5);
                for (auto& o : obs[k]) c.get_obs(p + o.name, o);
                auto unflat = [&](const std::vector<double>& flat, size_t w, std::vector<std::vector<double>>& out) {
                    out.clear();
                    if (w) for (size_t b = 0; b + w <= flat.size(); b += w) out.emplace_back(flat.begin() + b, flat.begin() + b + w);
                };
                unflat(c.get_vec<double>(p + "bins"), nobs, allbins[k]);
                unflat(c.get_vec<double>(p + "cbins"), 2 * ncls, cbins[k]);
                cacc[k] = c.get_vec<double>(p + "cacc");
                cfill[k] = c.get_val<int>(p + "cfill");
                grow_meas[k] = c.get_val<uint64_t>(p + "grow_meas");
            }
            if (pt) {
                drv.get(c, "pt.");
                c.get_rng("ptrng", ptrng);
                Ts = c.get_vec<double>("Ts");
                for (int k = 0; k < nT; ++k) R[k].beta = 1.0 / Ts[k];
            }
            step = c.get_val<int64_t>("step");
            bins_written = c.get_val<uint64_t>("bins_written");
            rf.truncate_bins(bins_written);
        } else {
            const std::string init = a["init"];
            if (init != "ice" && init != "random") throw std::runtime_error("init=random|ice");
            if (init == "ice" && !cl.is_pyrochlore()) throw std::runtime_error("init=ice needs a pyrochlore cluster");
            for (int k = 0; k < nT; ++k) {
                R[k].randomize(rng[k]);
                if (init == "ice") {
                    IceSampler is(cl);
                    is.set_ordered();
                    is.sample(rng[k], 100);
                    for (int i = 0; i < N; ++i) R[k].spin[i] = is.spins[i] > 0;
                    R[k].presize();             // a short string would melt the ice while the cutoff grows
                }
            }
            RunFolder::write_atomic(rf.dir / "vertex.txt", tab.summary() + "\n" + tab.vertex_report());
        }
        std::ostringstream man;
        man << "{\"program\": \"qmc-sse\", \"build\": " << build_json() << ", \"rng\": {\"algorithm\": " << json_str(rng_name())
            << ", \"master_seed\": " << seed << ", \"stream\": " << stream << ", \"slot_streams\": \"(stream << 20) + slot\"}, \"config\": {";
        bool first = true;
        for (auto& [k, v] : a) { man << (first ? "" : ", ") << json_str(k) << ": " << json_str(v); first = false; }
        man << "}, \"cluster\": {\"spec\": " << json_str(a["cluster"]) << ", \"n\": " << N << "}, \"model_hash\": "
            << json_str(model.hash()) << ", \"gauge\": " << json_str(model.gauge.empty() ? "trivial" : "sublattice/sign rule")
            << ", \"engine\": " << json_str(tab.summary()) << ", \"temperatures\": [";
        for (int k = 0; k < nT; ++k) man << (k ? ", " : "") << json_num(Ts[k]);
        man << "], \"observables\": [";
        for (int o = 0; o < nobs; ++o) man << (o ? ", " : "") << json_str(names[o]);
        man << "], \"units\": \"E, En, M, Ss, chis, rhos, chix, G<a>_<b>, Czz<a>_<b>, Gs, Gc, chiE, chi111 per site (1/N); "
               "G_ij = int_0^beta <S+_i(tau) S-_j + S-_i(tau) S+_j> dtau\", \"host\": " << json_str(hostname())
            << ", \"slurm_job_id\": " << json_str(env_or("SLURM_JOB_ID", "")) << ", \"written\": " << json_str(now_iso());
        rf.write_manifest(man.str() + ", \"status\": \"running\"}\n");

        auto save = [&]() {
            Checkpoint c;
            c.put_val("cfg_hash", cfg_hash);
            for (int k = 0; k < nT; ++k) {
                const std::string p = "s" + std::to_string(k) + ".";
                c.put_rng(p + "rng", rng[k]);
                c.put_vec(p + "spin", R[k].spin);
                c.put_vec(p + "ops", R[k].ops);
                c.put_val(p + "n", R[k].n);
                c.put_val(p + "nloops", R[k].nloops);
                c.put_val(p + "adapt", int(R[k].adapt));
                c.put_vec(p + "adapt_state", std::vector<double>{R[k].adapt_state.visits, R[k].adapt_state.opsum,
                                                                 double(R[k].adapt_state.sweeps)});
                c.put_vec(p + "stats", std::vector<uint64_t>{R[k].grow_events, R[k].loops, R[k].loop_steps, R[k].bounces,
                                                             R[k].aborts, R[k].sweeps});
                for (auto& o : obs[k]) c.put_obs(p + o.name, o);
                std::vector<double> flat, cflat;
                for (auto& b : allbins[k]) flat.insert(flat.end(), b.begin(), b.end());
                for (auto& b : cbins[k]) cflat.insert(cflat.end(), b.begin(), b.end());
                c.put_vec(p + "bins", flat);
                c.put_vec(p + "cbins", cflat);
                c.put_vec(p + "cacc", cacc[k]);
                c.put_val(p + "cfill", cfill[k]);
                c.put_val(p + "grow_meas", grow_meas[k]);
            }
            if (pt) {
                drv.put(c, "pt.");
                c.put_rng("ptrng", ptrng);
                c.put_vec("Ts", Ts);
            }
            c.put_val("step", step);
            c.put_val("bins_written", bins_written);
            c.save(ck);
        };

        const int64_t total = therm + sweeps;
        const auto t_start = std::chrono::steady_clock::now();
        uint64_t replica_sweeps = 0;
        Slots<std::vector<double>> sample(nT), gk(nT), ck2(nT);
        while (step < total) {
            const bool measuring = step >= therm;
#pragma omp parallel for schedule(dynamic, 1) num_threads(threads)
            for (int k = 0; k < nT; ++k) {
                if (measuring && R[k].adapt) { R[k].adapt = false; R[k].reset_stats(); }
                const uint64_t g0 = R[k].grow_events;
                R[k].sweep(rng[k], true);
                if (measuring) {
                    const auto tm0 = progress ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
                    if (R[k].grow_events != g0) ++grow_meas[k];
                    R[k].measure(sample[k]);
                    if (ncls) {
                        R[k].corr(gk[k], ck2[k]);
                        for (int c = 0; c < ncls; ++c) { cacc[k][c] += gk[k][c]; cacc[k][ncls + c] += ck2[k][c]; }
                        if (++cfill[k] == bl) {
                            for (auto& x : cacc[k]) x /= bl;
                            cbins[k].push_back(cacc[k]);
                            std::fill(cacc[k].begin(), cacc[k].end(), 0.0);
                            cfill[k] = 0;
                        }
                    }
                    if (progress) tmeas[k] += std::chrono::duration<double>(std::chrono::steady_clock::now() - tm0).count();
                }
            }
            if (pt) {
                if (step == therm) drv.reset_stats();
                auto lr = [&](int k) { return double(R[k].n - R[k + 1].n) * std::log(R[k + 1].beta / R[k].beta); };
                auto sw = [&](int k) { R[k].swap_config(R[k + 1]); };
                drv.sweep(ptrng, lr, sw);
                for (size_t i = 0; i < fb_end.size(); ++i)
                    if (step + 1 == fb_end[i]) {
                        std::vector<double> Tn = Ts;
                        if (drv.feedback(Tn)) {
                            Ts = Tn;
                            for (int k = 0; k < nT; ++k) R[k].beta = 1.0 / Ts[k];
                        }
                        std::ostringstream fb;
                        fb << "# pt feedback " << i + 1 << "/" << fb_end.size() << " at sweep " << step + 1 << ": T =";
                        for (double t : Ts) fb << " " << t;
                        std::cout << fb.str() << std::endl;
                        drv.reset_stats();
                    }
            }
            if (measuring)
                for (int k = 0; k < nT; ++k)
                    for (int o = 0; o < nobs; ++o) obs[k][o].add(sample[k][o]);
            ++step;
            replica_sweeps += nT;
            if (progress && step % progress == 0) {
                const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
                for (int k = 0; k < nT; ++k) {
                    LoopDiag& d = R[k].diag;
                    uint64_t nl = 0;
                    for (auto c : d.count) nl += c;
                    std::ostringstream pl;
                    pl << "# progress slot=" << k << " step=" << step << " phase=" << (step <= therm ? "therm" : "meas")
                       << " n=" << R[k].n << " nloops=" << R[k].nloops << " last_visits=" << R[k].last_steps
                       << " phases=" << d.phases << " mean_visits=" << (d.phases ? double(d.visits) / double(d.phases) : 0.0)
                       << " max_visits=" << d.max_phase << " loops=" << nl
                       << " mean_loop=" << (nl ? double(d.visits) / double(nl) : 0.0) << " max_loop=" << d.max_loop
                       << " aborts=" << R[k].aborts << " sec=" << sec;
                    const SweepTimes& tt = R[k].times;
                    const double w = double(progress);
                    pl << " t_diag=" << tt.diag / w << " t_grow=" << tt.grow / w << " t_link=" << tt.link / w
                       << " t_same=" << tt.same / w << " t_loop=" << tt.loop / w << " t_back=" << tt.back / w
                       << " t_meas=" << tmeas[k] / w << " hist=";
                    bool f = true;
                    for (int b = 0; b < 64; ++b)
                        if (d.count[b]) { pl << (f ? "" : ",") << b << ":" << d.count[b] << ":" << d.vis[b]; f = false; }
                    std::cerr << pl.str() << "\n";
                    d.clear();
                    R[k].times.clear();
                    tmeas[k] = 0;
                }
                std::cerr.flush();
            }
            bool new_bins = false;
            if (measuring && !obs[0][0].done_bins.empty()) {
                std::ostringstream line;
                const size_t nb = obs[0][0].done_bins.size();
                for (size_t b = 0; b < nb; ++b) {
                    line << "{\"bin\": " << bins_written++;
                    for (int k = 0; k < nT; ++k) {
                        std::vector<double> row(nobs);
                        for (int o = 0; o < nobs; ++o) {
                            row[o] = obs[k][o].done_bins[b];
                            line << ", \"" << names[o] << "@" << k << "\": " << json_num(row[o]);
                        }
                        allbins[k].push_back(row);
                    }
                    line << "}\n";
                }
                for (auto& v : obs) for (auto& o : v) o.done_bins.clear();
                rf.append_bins(line.str());
                new_bins = true;
            }
            // checkpoints: every ckpt_every bins, and in thermalization every ckpt_every * bin sweeps (so a run stopped by a
            // time limit before measuring can resume), at the end of thermalization, at stop_after and at the end
            if ((new_bins && bins_written % ckpt_every == 0) || (step < therm && step % (int64_t(ckpt_every) * bl) == 0) ||
                step == therm || step == stop_after || step == total)
                save();
            if (step == stop_after && step < total) {
                std::cout << "stopped after " << step << " steps (stop_after); resume=1 continues\n";
                return 0;
            }
        }
        for (int k = 0; k < nT; ++k) {
            const std::string e = R[k].check();
            if (!e.empty()) throw std::runtime_error("self-test failed at T=" + std::to_string(Ts[k]) + ": " + e);
        }

        std::ostringstream S, W, L, Cc;
        S << "slot,T,observable,mean,error,error_source,tau_int,n_samples,flags\n";
        W << "T";
        for (auto& nm : names) W << "," << nm << ",d" << nm;
        W << ",C,dC,chiu,dchiu,flags\n";
        const std::string dirty = build_dirty() ? "dirty" : "";
        auto addflag = [](std::string& f, const std::string& x) { if (!x.empty()) f += (f.empty() ? "" : ";") + x; };
        for (int k = 0; k < nT; ++k) {
            const double beta = 1.0 / Ts[k];
            const auto& B = allbins[k];
            std::string wflags;
            for (int o : {iE, iM2}) {
                const size_t nb = B.size(), hh = nb / 2;
                if (hh < 4) break;
                double m1 = 0, m2 = 0, v1 = 0, v2 = 0;
                for (size_t b = 0; b < hh; ++b) { m1 += B[b][o]; m2 += B[hh + b][o]; }
                m1 /= hh; m2 /= hh;
                for (size_t b = 0; b < hh; ++b) { v1 += (B[b][o] - m1) * (B[b][o] - m1); v2 += (B[hh + b][o] - m2) * (B[hh + b][o] - m2); }
                const double se = std::sqrt(v1 / (hh - 1) / hh + v2 / (hh - 1) / hh);
                if (se > 0 && std::abs(m1 - m2) > 3 * se) { addflag(wflags, "not-thermalized"); break; }
            }
            if (grow_meas[k]) addflag(wflags, "cutoff-grew");
            if (R[k].aborts) addflag(wflags, "loop-aborts");
            addflag(wflags, dirty);
            W << json_num(Ts[k]);
            for (int o = 0; o < nobs; ++o) {
                const Observable& x = obs[k][o];
                std::string f = x.plateau() ? "" : "no-plateau";
                addflag(f, dirty);
                S << k << "," << json_num(Ts[k]) << "," << x.name << "," << json_num(x.mean()) << "," << json_num(x.binned_error())
                  << ",bins," << json_num(x.tau_int()) << "," << x.count() << "," << f << "\n";
                W << "," << json_num(x.mean()) << "," << json_num(x.binned_error());
                if (!x.plateau() && o == iE) addflag(wflags, "no-plateau:E");
            }
            const auto C = jackknife(B, [&](const std::vector<double>& m) { return (m[iN2] - m[iN] * m[iN] - m[iN]) / N; });
            const auto X = jackknife(B, [&](const std::vector<double>& m) { return beta * (m[iM2] - N * m[iM] * m[iM]); });
            for (auto [nm, v] : {std::pair<const char*, std::pair<double, double>>{"C", C}, {"chiu", X}})
                S << k << "," << json_num(Ts[k]) << "," << nm << "," << json_num(v.first) << "," << json_num(v.second)
                  << ",jackknife32,," << obs[k][0].count() << "," << dirty << "\n";
            W << "," << json_num(C.first) << "," << json_num(C.second) << "," << json_num(X.first) << "," << json_num(X.second)
              << "," << wflags << "\n";
        }
        L << "slot,T,nloops,loops,mean_loop_length,bounce_fraction,aborts,cutoff,n_mean\n";
        for (int k = 0; k < nT; ++k) {
            const auto& r = R[k];
            L << k << "," << json_num(Ts[k]) << "," << r.nloops << "," << r.loops << ","
              << json_num(r.loops ? double(r.loop_steps) / r.loops : NAN) << ","
              << json_num(r.loop_steps ? double(r.bounces) / r.loop_steps : NAN) << "," << r.aborts << "," << r.ops.size() << ","
              << json_num(obs[k][iN].mean()) << "\n";
        }
        if (ncls) {
            Cc << "slot,T,class,sub_i,j,G,dG,Czz,dCzz\n";
            for (int k = 0; k < nT; ++k) {
                const auto& B = cbins[k];
                const size_t nb = B.size();
                for (int c = 0; c < ncls; ++c) {
                    double m[2] = {0, 0}, v[2] = {0, 0};
                    for (int q = 0; q < 2; ++q) {
                        for (auto& b : B) m[q] += b[q * ncls + c];
                        m[q] /= std::max<size_t>(nb, 1);
                        for (auto& b : B) v[q] += (b[q * ncls + c] - m[q]) * (b[q * ncls + c] - m[q]);
                        v[q] = nb > 1 ? std::sqrt(v[q] / (nb - 1) / nb) : NAN;
                    }
                    Cc << k << "," << json_num(Ts[k]) << "," << c << "," << c / N << "," << c % N << "," << json_num(m[0]) << ","
                       << json_num(v[0]) << "," << json_num(m[1]) << "," << json_num(v[1]) << "\n";
                }
            }
            RunFolder::write_atomic(rf.dir / "corr.csv", Cc.str());
        }
        RunFolder::write_atomic(rf.dir / "summary.csv", S.str());
        RunFolder::write_atomic(rf.dir / "thermo.csv", W.str());
        RunFolder::write_atomic(rf.dir / "loops.csv", L.str());
        if (pt) RunFolder::write_atomic(rf.dir / "pt.csv", drv.csv(Ts));
        const double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
        auto pt_tail = [&]() {   // pt=1 only: the ladder after feedback and the round trips (pt=0: no pt entries)
            if (!pt) return std::string();
            std::ostringstream o;
            o << ", \"pt\": {\"temperatures\": [";
            for (int k = 0; k < nT; ++k) o << (k ? ", " : "") << json_num(Ts[k]);
            o << "], \"requested_temperatures\": [";
            for (int k = 0; k < nT; ++k) o << (k ? ", " : "") << json_num(Treq[k]);
            o << "], \"round_trips\": " << drv.round_trips << ", \"measured_rounds\": " << drv.rounds - drv.rounds0 << "}";
            return o.str();
        };
        rf.write_manifest(man.str() + ", \"status\": \"complete\", \"steps_done\": " + std::to_string(step) +
                          ", \"elapsed_seconds\": " + json_num(el) + ", \"threads\": " + std::to_string(threads) +
                          ", \"sweeps_per_second\": " + json_num(replica_sweeps / el) + pt_tail() + "}\n");
        std::printf("%-9s %-14s %-11s %-14s %-11s %-12s %s\n", "T", "E", "dE", "C", "dC", "bounce", "flags");
        std::istringstream wr(W.str());
        std::string line;
        std::getline(wr, line);
        for (int k = 0; k < nT; ++k) {
            const auto C = jackknife(allbins[k], [&](const std::vector<double>& m) { return (m[iN2] - m[iN] * m[iN] - m[iN]) / N; });
            std::getline(wr, line);
            const auto& r = R[k];
            std::printf("%-9.5g %-14.8g %-11.3g %-14.8g %-11.3g %-12.4g %s\n", Ts[k], obs[k][iE].mean(), obs[k][iE].binned_error(),
                        C.first, C.second, r.loop_steps ? double(r.bounces) / r.loop_steps : 0.0, line.substr(line.rfind(',') + 1).c_str());
        }
    } catch (const std::exception& e) {
        std::cerr << "qmc-sse: " << e.what() << "\n";
        return 1;
    }
    return 0;
}
