// qmc-gsse: general directed-loop SSE (stage S7, qmc/sse_general.hpp) for any spin model in a spin_model/1
// explicit-form file whose terms act on one or two sites, any S per site, sign-free after a pi rotation about the local
// z axis on some set of sites. Every other model is refused with the reason (exit code 3, nothing written).
//
//   qmc-gsse model=<explicit.json> T=0.5,1 (or Tmin, Tmax, nT) sweeps=100000 therm=10000 bin=100 seed=1 stream=0
//            out=runs/x [eps=auto|<value>] [pattern=gauge|none|file:<path>] [sectors=0,1] [threads=1]
//            [ckpt_every=10] [stop_after=<sweeps>] [resume=1] [allow_dirty=1] [dry=1]
// A lattice-form file is expanded first: python -m qmc_suite.spinmodel explicit <file> > <explicit.json> (it also
// records the spin_model model hash in the file's meta, which every run folder then carries).
// dry=1 prints the certificate and the vertex tables and exits (no out needed).
// Temperatures run as independent chains (slot k: RNG stream (stream << 20) + k), in parallel over threads,
// bit-identical for any thread count, resumable from the checkpoint.
// Output folder: manifest.json, bins.jsonl (keys <obs>@<slot>), summary.csv, thermo.csv (one row per T: every
// observable with its bin error, and by a jackknife over every bin (<= 32 blocks) C = (<n^2> - <n>^2 - <n>)/N,
// chiz = <Xz> - beta N <M>^2, chis = <Xs> - beta N <Ms>^2 with a pattern, and per sector m: P<m> = <w<m>> and the sector
// energy per site E<m> = (shift - <nw<m>> / (<w<m>> beta)) / N), loops.csv, vertex.txt, checkpoint/.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <fstream>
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
#include "qmc/observable.hpp"
#include "qmc/slots.hpp"
#include "qmc/sse_general.hpp"

using namespace qmc;

static std::vector<double> parse_list(const std::string& s) {
    std::vector<double> v;
    std::stringstream ss(s);
    std::string x;
    while (std::getline(ss, x, ',')) if (!x.empty()) v.push_back(std::stod(x));
    return v;
}

static std::string slurp(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("cannot read " + path);
    std::ostringstream s;
    s << f.rdbuf();
    return s.str();
}

int main(int argc, char** argv) {
    const std::vector<OptSpec> spec = {
        {"config", "", "flat TOML file with any of these keys (the command line overrides it)"},
        {"model", "", "spin_model/1 explicit-form file (python -m qmc_suite.spinmodel explicit <file> expands any file)"},
        {"eps", "auto", "directed-loop vertex constant: auto (per vertex type) or a value >= 0 (energy units)"},
        {"pattern", "gauge", "staggering weights of Ms: gauge ((-1)^g_i, if the gauge is not trivial) | none | file:<path>"},
        {"sectors", "", "U(1) models: total S^z values m whose indicator w<m> and n w<m> are recorded (sector energies)"},
        {"T", "", "temperatures, comma-separated (same unit as the couplings, k_B = 1)"},
        {"Tmin", "0", "with Tmax, nT: nT temperatures spaced geometrically (instead of T)"},
        {"Tmax", "0", "highest temperature of the geometric grid"},
        {"nT", "0", "number of temperatures of the geometric grid"},
        {"sweeps", "100000", "measurement sweeps per temperature"},
        {"therm", "10000", "thermalization sweeps per temperature (not measured)"},
        {"bin", "100", "sweeps per bin of bins.jsonl (errors come from the bins)"},
        {"seed", "1", "master seed of the random number streams"},
        {"stream", "0", "stream id: runs with the same seed and different streams are independent"},
        {"out", "", "run folder to create (required unless dry=1; never overwritten)"},
        {"threads", "1", "OpenMP threads (over temperatures); output identical for any count"},
        {"ckpt_every", "10", "write a checkpoint every this many bins"},
        {"stop_after", "0", "stop after this many sweeps, thermalization included, with a checkpoint (0 = run to the end)"},
        {"resume", "0", "1 = continue the run folder `out` from its checkpoint"},
        {"allow_dirty", "0", "1 = allow a build with uncommitted changes (outputs flagged dirty)"},
        {"dry", "0", "1 = print the sign certificate and the vertex tables, then exit"}};
    const std::string usage =
        "qmc-gsse: general directed-loop stochastic series expansion for any spin model whose terms act on one or two\n"
        "sites (any S per site), sign-free after a pi rotation about the local z axis on some sites. Reads a spin_model/1\n"
        "explicit-form file; refuses every other model with the reason (exit code 3). Writes manifest.json, bins.jsonl,\n"
        "summary.csv, thermo.csv (E, C, chiz, ... per site with errors), loops.csv into out=<folder>.\n"
        "  qmc-gsse model=chain.json T=0.5,1 sweeps=100000 therm=10000 seed=1 out=runs/x";
    std::map<std::string, std::string> a, cli;
    if (const int rc = parse_command_line(argc, argv, "qmc-gsse", usage, spec, a, cli); rc >= 0) return rc;
    try {
        std::cout << build_line("qmc-gsse") << std::endl;
        apply_config_and_command_line(a, cli, spec);
        if (a["model"].empty()) throw std::runtime_error("model=<spin_model/1 explicit-form file> is required");
        const std::string model_text = slurp(a["model"]);
        const GModel gm = read_spin_model(model_text);
        const double eps = a["eps"] == "auto" ? -1.0 : std::stod(a["eps"]);
        if (a["eps"] != "auto" && eps < 0) throw std::runtime_error("eps must be auto or >= 0");
        std::string pat = a["pattern"];
        std::vector<double> pw;
        if (pat.rfind("file:", 0) == 0) {
            std::istringstream pf(slurp(pat.substr(5)));
            double x;
            while (pf >> x) pw.push_back(x);
            pat = "none";
        }
        GsseTables tab(gm, eps, pat);
        if (!pw.empty()) tab.set_pattern(pw);
        tab.set_sectors(parse_list(a["sectors"]));
        const int N = tab.N;
        std::cout << tab.summary() << "\n";
        if (a["dry"] == "1") {
            std::cout << "sign certificate: sign-free under gauge: " << tab.gauge_text << "\ngauge:";
            for (int g : tab.gauge) std::cout << " " << g;
            std::cout << "\nobservables:";
            for (auto& o : tab.obs_names()) std::cout << " " << o;
            std::cout << "\nengine_hash: " << tab.hash() << "\nspin_model_hash: " << tab.spin_model_hash << "\n"
                      << tab.vertex_report();
            return 0;
        }
        if (a["out"].empty()) throw std::runtime_error("out=<run folder> is required");
        const uint64_t seed = std::stoull(a["seed"]), stream = std::stoull(a["stream"]);
        const int64_t sweeps = std::stoll(a["sweeps"]), therm = std::stoll(a["therm"]), stop_after = std::stoll(a["stop_after"]);
        const int bl = std::stoi(a["bin"]), ckpt_every = std::max(1, std::stoi(a["ckpt_every"])), threads = std::max(1, std::stoi(a["threads"]));
        if (bl < 1) throw std::runtime_error("bin must be >= 1");
        const bool resume = a["resume"] == "1";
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
        const auto names = tab.obs_names();
        auto idx = [&](const std::string& nm) { return int(std::find(names.begin(), names.end(), nm) - names.begin()); };
        const int nobs = (int)names.size(), iN = idx("n"), iN2 = idx("n2"), iE = idx("E"), iM = idx("M"), iM2 = idx("M2"), iXz = idx("Xz");
        const bool pat_on = !tab.pattern.empty();
        const int iMs = pat_on ? idx("Ms") : -1, iXs = pat_on ? idx("Xs") : -1;

        RunFolder rf(a["out"], resume, a["allow_dirty"] == "1");
        std::string cfg;
        for (auto& [k, v] : a)
            if (k != "resume" && k != "stop_after" && k != "threads" && k != "allow_dirty" && k != "ckpt_every" && k != "config" && k != "dry")
                cfg += k + "=" + v + "\n";
        const uint64_t cfg_hash = Checkpoint::fnv(cfg + tab.canonical());

        Slots<SseGeneral> R;
        Slots<Rng> rng;
        for (int k = 0; k < nT; ++k) { R.emplace_back(tab, 1.0 / Ts[k]); rng.emplace_back(seed, (stream << 20) + k); }
        std::vector<std::vector<Observable>> obs(nT);
        for (auto& v : obs) for (auto& nm : names) v.emplace_back(nm, bl);
        std::vector<std::vector<std::vector<double>>> allbins(nT);
        Slots<uint64_t> grow_meas(nT);
        int64_t step = 0;
        uint64_t bins_written = 0;
        const auto ck = rf.dir / "checkpoint" / "state.bin";
        if (resume) {
            Checkpoint c = Checkpoint::load(ck);
            if (c.get_val<uint64_t>("cfg_hash") != cfg_hash) throw std::runtime_error("resume: the options or the model differ from the checkpoint");
            for (int k = 0; k < nT; ++k) {
                const std::string p = "s" + std::to_string(k) + ".";
                c.get_rng(p + "rng", rng[k]);
                R[k].q = c.get_vec<uint8_t>(p + "q");
                R[k].ops = c.get_vec<int64_t>(p + "ops");
                R[k].n = c.get_val<int64_t>(p + "n");
                R[k].nloops = c.get_val<int64_t>(p + "nloops");
                R[k].adapt = c.get_val<int>(p + "adapt") != 0;
                const auto as = c.get_vec<double>(p + "adapt_state");
                R[k].adapt_state.visits = as.at(0); R[k].adapt_state.opsum = as.at(1); R[k].adapt_state.sweeps = (int64_t)as.at(2);
                R[k].adapt_state.capped = as.size() > 3 ? as[3] : as.at(0);   // checkpoints before the capped sum
                const auto st = c.get_vec<uint64_t>(p + "stats");
                R[k].grow_events = st.at(0); R[k].loops = st.at(1); R[k].loop_steps = st.at(2); R[k].bounces = st.at(3);
                R[k].aborts = st.at(4); R[k].sweeps = st.at(5); R[k].nostart = st.at(6);
                for (auto& o : obs[k]) c.get_obs(p + o.name, o);
                const auto flat = c.get_vec<double>(p + "bins");
                allbins[k].clear();
                for (size_t b = 0; b + nobs <= flat.size(); b += nobs) allbins[k].emplace_back(flat.begin() + b, flat.begin() + b + nobs);
                grow_meas[k] = c.get_val<uint64_t>(p + "grow_meas");
            }
            step = c.get_val<int64_t>("step");
            bins_written = c.get_val<uint64_t>("bins_written");
            rf.truncate_bins(bins_written);
        } else {
            for (int k = 0; k < nT; ++k) R[k].randomize(rng[k]);
            RunFolder::write_atomic(rf.dir / "vertex.txt", tab.summary() + "\n" + tab.vertex_report());
        }
        std::string gstr;
        for (int g : tab.gauge) gstr += char('0' + g);
        std::ostringstream man;
        man << "{\"program\": \"qmc-gsse\", \"build\": " << build_json() << ", \"rng\": {\"algorithm\": " << json_str(rng_name())
            << ", \"master_seed\": " << seed << ", \"stream\": " << stream << ", \"slot_streams\": \"(stream << 20) + slot\"}, \"config\": {";
        bool first = true;
        for (auto& [k, v] : a) { man << (first ? "" : ", ") << json_str(k) << ": " << json_str(v); first = false; }
        man << "}, \"model\": {\"file\": " << json_str(a["model"]) << ", \"name\": " << json_str(tab.model_name)
            << ", \"energy_unit\": " << json_str(gm.energy_unit) << ", \"spin_model_hash\": " << json_str(tab.spin_model_hash)
            << ", \"file_fnv\": " << json_str([&] { char b[17]; std::snprintf(b, sizeof b, "%016llx", (unsigned long long)Checkpoint::fnv(model_text)); return std::string(b); }())
            << ", \"n\": " << N << "}, \"model_hash\": " << json_str(tab.hash()) << ", \"gauge\": " << json_str(tab.gauge_text)
            << ", \"gauge_sites\": " << json_str(gstr) << ", \"u1\": " << (tab.u1 ? "true" : "false")
            << ", \"engine\": " << json_str(tab.summary()) << ", \"temperatures\": [";
        for (int k = 0; k < nT; ++k) man << (k ? ", " : "") << json_num(Ts[k]);
        man << "], \"observables\": [";
        for (int o = 0; o < nobs; ++o) man << (o ? ", " : "") << json_str(names[o]);
        man << "], \"units\": \"E, M, M2, Xz, Ms, Ms2, Xs per site (1/N); n, n2, w<m>, nw<m> per configuration; m = S^z in each site's frame\", \"host\": "
            << json_str(hostname()) << ", \"slurm_job_id\": " << json_str(env_or("SLURM_JOB_ID", "")) << ", \"written\": " << json_str(now_iso());
        rf.write_manifest(man.str() + ", \"status\": \"running\"}\n");

        auto save = [&]() {
            Checkpoint c;
            c.put_val("cfg_hash", cfg_hash);
            for (int k = 0; k < nT; ++k) {
                const std::string p = "s" + std::to_string(k) + ".";
                c.put_rng(p + "rng", rng[k]);
                c.put_vec(p + "q", R[k].q);
                c.put_vec(p + "ops", R[k].ops);
                c.put_val(p + "n", R[k].n);
                c.put_val(p + "nloops", R[k].nloops);
                c.put_val(p + "adapt", int(R[k].adapt));
                c.put_vec(p + "adapt_state", std::vector<double>{R[k].adapt_state.visits, R[k].adapt_state.opsum,
                                                                    double(R[k].adapt_state.sweeps), R[k].adapt_state.capped});
                c.put_vec(p + "stats", std::vector<uint64_t>{R[k].grow_events, R[k].loops, R[k].loop_steps, R[k].bounces,
                                                             R[k].aborts, R[k].sweeps, R[k].nostart});
                for (auto& o : obs[k]) c.put_obs(p + o.name, o);
                std::vector<double> flat;
                for (auto& b : allbins[k]) flat.insert(flat.end(), b.begin(), b.end());
                c.put_vec(p + "bins", flat);
                c.put_val(p + "grow_meas", grow_meas[k]);
            }
            c.put_val("step", step);
            c.put_val("bins_written", bins_written);
            c.save(ck);
        };

        const int64_t total = therm + sweeps;
        const auto t_start = std::chrono::steady_clock::now();
        uint64_t replica_sweeps = 0;
        Slots<std::vector<double>> sample(nT);
        while (step < total) {
            const bool measuring = step >= therm;
#pragma omp parallel for schedule(dynamic, 1) num_threads(threads)
            for (int k = 0; k < nT; ++k) {
                if (measuring && R[k].adapt) { R[k].adapt = false; R[k].reset_stats(); }
                const uint64_t g0 = R[k].grow_events;
                R[k].sweep(rng[k], true);
                if (measuring) {
                    if (R[k].grow_events != g0) ++grow_meas[k];
                    R[k].measure(sample[k]);
                }
            }
            if (measuring)
                for (int k = 0; k < nT; ++k)
                    for (int o = 0; o < nobs; ++o) obs[k][o].add(sample[k][o]);
            ++step;
            replica_sweeps += nT;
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

        std::ostringstream S, W, L;
        S << "slot,T,observable,mean,error,error_source,tau_int,n_samples,flags\n";
        W << "T";
        for (auto& nm : names) W << "," << nm << ",d" << nm;
        W << ",C,dC,chiz,dchiz";
        if (pat_on) W << ",chis,dchis";
        for (double m : tab.sectors) { const std::string sn = GsseTables::sector_name(m); W << ",P" << sn << ",dP" << sn << ",E" << sn << ",dE" << sn; }
        W << ",flags\n";
        const std::string dirty = build_dirty() ? "dirty" : "";
        auto addflag = [](std::string& f, const std::string& x) { if (!x.empty()) f += (f.empty() ? "" : ";") + x; };
        auto jk = [](const std::vector<std::vector<double>>& B, auto f) { return qmc::block_jackknife(B, f, 32); };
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
            {   // few-loops: the measuring sweeps' own attempts and visits ask for over 4 times the loops per sweep that
                // thermalization fixed (2 <n> / visits per attempt): the run covers well under a quarter of the string
                // per sweep and may not be equilibrated
                const auto& r = R[k];
                const double tries = double(r.loops + r.nostart);
                const double want = r.loop_steps ? 2.0 * obs[k][iN].mean() * tries / double(r.loop_steps) : 0.0;
                if (double(r.nloops) < 0.25 * want) addflag(wflags, "few-loops");
            }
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
            std::vector<std::pair<std::string, std::pair<double, double>>> der;
            der.push_back({"C", jk(B, [&](const std::vector<double>& m) { return (m[iN2] - m[iN] * m[iN] - m[iN]) / N; })});
            der.push_back({"chiz", jk(B, [&](const std::vector<double>& m) { return m[iXz] - beta * N * m[iM] * m[iM]; })});
            if (pat_on) der.push_back({"chis", jk(B, [&](const std::vector<double>& m) { return m[iXs] - beta * N * m[iMs] * m[iMs]; })});
            for (double sm : tab.sectors) {
                const std::string sn = GsseTables::sector_name(sm);
                const int iw = idx("w" + sn), inw = idx("nw" + sn);
                der.push_back({"P" + sn, jk(B, [&](const std::vector<double>& m) { return m[iw]; })});
                der.push_back({"E" + sn, jk(B, [&](const std::vector<double>& m) {
                                   return m[iw] > 0 ? (tab.shift - m[inw] / (m[iw] * beta)) / N : NAN; })});
            }
            for (auto& [nm, v] : der) {
                S << k << "," << json_num(Ts[k]) << "," << nm << "," << json_num(v.first) << "," << json_num(v.second)
                  << ",jackknife32,," << obs[k][0].count() << "," << dirty << "\n";
                W << "," << json_num(v.first) << "," << json_num(v.second);
            }
            W << "," << wflags << "\n";
        }
        L << "slot,T,nloops,loops,mean_loop_length,bounce_fraction,no_start,aborts,cutoff,n_mean\n";
        for (int k = 0; k < nT; ++k) {
            const auto& r = R[k];
            L << k << "," << json_num(Ts[k]) << "," << r.nloops << "," << r.loops << ","
              << json_num(r.loops ? double(r.loop_steps) / r.loops : NAN) << ","
              << json_num(r.loop_steps ? double(r.bounces) / r.loop_steps : NAN) << "," << r.nostart << "," << r.aborts << ","
              << r.ops.size() << "," << json_num(obs[k][iN].mean()) << "\n";
        }
        RunFolder::write_atomic(rf.dir / "summary.csv", S.str());
        RunFolder::write_atomic(rf.dir / "thermo.csv", W.str());
        RunFolder::write_atomic(rf.dir / "loops.csv", L.str());
        const double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
        rf.write_manifest(man.str() + ", \"status\": \"complete\", \"steps_done\": " + std::to_string(step) +
                          ", \"elapsed_seconds\": " + json_num(el) + ", \"threads\": " + std::to_string(threads) +
                          ", \"sweeps_per_second\": " + json_num(replica_sweeps / el) + "}\n");
        std::printf("%-9s %-14s %-11s %-14s %-11s %-12s\n", "T", "E", "dE", "C", "dC", "bounce");
        for (int k = 0; k < nT; ++k) {
            const auto C = jk(allbins[k], [&](const std::vector<double>& m) { return (m[iN2] - m[iN] * m[iN] - m[iN]) / N; });
            const auto& r = R[k];
            std::printf("%-9.5g %-14.8g %-11.3g %-14.8g %-11.3g %-12.4g\n", Ts[k], obs[k][iE].mean(), obs[k][iE].binned_error(),
                        C.first, C.second, r.loop_steps ? double(r.bounces) / r.loop_steps : 0.0);
        }
    } catch (const GsseRefusal& e) {
        std::cerr << "qmc-gsse: refused: " << e.what() << "\n";
        return 3;
    } catch (const std::exception& e) {
        std::cerr << "qmc-gsse: " << e.what() << "\n";
        return 1;
    }
    return 0;
}
