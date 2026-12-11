// qmc-tfim: SSE quantum Monte Carlo of (random-)transverse-field Ising models, with replica exchange in temperature.
// Pyrochlore model (energies in any unit, e.g. K with k_B = 1):
//   H = Jzz sum_<ij> S^z_i S^z_j - h sum_i (n.z_i) S^z_i - sum_i Delta_i S^x_i,   n = field/|field|
//       [+ J2, J3a, J3b sum S^z_i S^z_j over further-neighbour bonds, all along the local axes: J2 = shell 2
//        (sqrt 3 r_nn, 12 per site), J3a = shell 3 (2 r_nn) with a site at the midpoint (along a bond chain, 6 per
//        site), J3b = shell 3 across a hexagon (6 per site); bond classes EJ2, EJ3a, EJ3b in thermo.csv]
// Other lattices: zz on shell-1 bonds, field -h sum S^z_i, same transverse term.
//
//   qmc-tfim cluster=pyrochlore:L=2 Jzz=1 [J2=0 J3a=0 J3b=0] h=0 field=1,1,1 dist=halflorentz W=1 cutoff=10 disorder_seed=1
//            realization=0 T=0.1,0.2,0.5 (or Tmin=0.05 Tmax=1 nT=16, geometric) sweeps=10000 therm=2000 bin=20
//            seed=1 stream=0 out=runs/x [pt=1] [anneal=0] [plaq=tet|bond] [eps=0] [tet_pairs=1] [threads=1] [ckpt_every=10]
//            [stop_after=<steps>] [resume=1] [allow_dirty=1] [delta_file=<one Delta per line>]
// dist: halflorentz (W, cutoff), gauss (mean, sigma), box (lo, hi), delta (value). Delta_i = draw from
// Rng(disorder_seed, realization), identical in Python (qmc_suite.draw_disorder).
// pt=1 swaps neighbouring temperatures every sweep; SSE swaps need dbeta/beta ~ 1/sqrt(<n>) between neighbours (pt.csv
// shows the rates). anneal=1 thermalizes the slots one after another from the highest T down, each starting from the
// configuration of the slot above (therm sweeps each); a run killed during the anneal cannot resume.
// Output folder: manifest.json, disorder.json, bins.jsonl (keys <obs>@<slot>), summary.csv (long), thermo.csv (one row
// per T: mean and error of every observable and of C = (<n^2>-<n>^2-<n>)/N and dMdT = -beta(<M n> - <M><n>), the
// latter two by a jackknife over every bin in <= 32 blocks), pt.csv (swap rates, flow), frozen.csv, checkpoint/.
// Frozen sites: a site is frozen in a slot if, over the whole measurement, it never had a flip operator and its
// state never changed: every measured configuration has it in one classical state. Nearly classical sites
// (Delta_i << T) in an interacting background freeze at low T (docs/sse_ising.md); their thermal average is then
// a single state and the in-run errors do not see it. thermo.csv flags "frozen:<count>", pt.csv column
// frozen_sites, frozen.csv one row per frozen site (slot, T, site, Delta, S^z). Diagnostic only: no random numbers.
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
#include "qmc/io.hpp"
#include "qmc/jackknife.hpp"
#include "qmc/slots.hpp"
#include "qmc/sse_ising.hpp"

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
        {"cluster", "pyrochlore:L=1", "lattice and size: pyrochlore:L=2, chain:L=32, square:L=8, <lattice>:M=..."},
        {"Jzz", "1", "S^z S^z coupling on nearest-neighbour bonds (energy unit of the run, e.g. K)"},
        {"J2", "0", "pyrochlore: S^z S^z coupling of second neighbours (distance sqrt(3) r_nn, 12 per site)"},
        {"J3a", "0", "pyrochlore: S^z S^z coupling of third neighbours along a bond chain (2 r_nn, site at the midpoint, 6 per site)"},
        {"J3b", "0", "pyrochlore: S^z S^z coupling of third neighbours across a hexagon (2 r_nn, no site at the midpoint, 6 per site)"},
        {"h", "0", "longitudinal field: -h sum (n.z_i) S^z_i on the pyrochlore (local z axes), -h sum S^z elsewhere"},
        {"field", "1,1,1", "pyrochlore: field direction n (cubic axes)"},
        {"dist", "delta", "transverse fields Delta_i: delta (value) | halflorentz (W, cutoff) | gauss (mean, sigma) | box (lo, hi)"},
        {"W", "1", "dist=halflorentz: half width"},
        {"cutoff", "0", "dist=halflorentz: largest Delta (0 = none)"},
        {"mean", "0", "dist=gauss: mean"},
        {"sigma", "1", "dist=gauss: standard deviation"},
        {"lo", "0", "dist=box: lower end"},
        {"hi", "1", "dist=box: upper end"},
        {"value", "0", "dist=delta: Delta of every site; H has - sum Delta_i S^x_i"},
        {"delta_file", "", "file with one Delta_i per line (overrides dist)"},
        {"disorder_seed", "1", "seed of the disorder draw"},
        {"realization", "0", "disorder realization (stream of the disorder draw)"},
        {"T", "", "temperatures, comma-separated (same unit as the couplings, k_B = 1)"},
        {"Tmin", "0", "with Tmax, nT: nT temperatures spaced geometrically (instead of T)"},
        {"Tmax", "0", "highest temperature of the geometric grid"},
        {"nT", "0", "number of temperatures of the geometric grid"},
        {"sweeps", "10000", "measurement sweeps per temperature"},
        {"therm", "2000", "thermalization sweeps per temperature (not measured)"},
        {"bin", "20", "sweeps per bin of bins.jsonl (errors come from the bins)"},
        {"seed", "1", "master seed of the random number streams"},
        {"stream", "0", "stream id: runs with the same seed and different streams are independent"},
        {"pt", "1", "1 = replica exchange between neighbouring temperatures after every sweep"},
        {"anneal", "0", "1 = thermalize the temperatures one after another from the hottest down"},
        {"plaq", "tet", "diagonal plaquettes: tet (pyrochlore tetrahedra) | bond"},
        {"eps", "0", "constant >= 0 added to every plaquette weight"},
        {"tet_pairs", "1", "1 = pair the legs of tetrahedron vertices in the cluster update"},
        {"out", "", "run folder to create (required; never overwritten)"},
        {"threads", "1", "OpenMP threads (over replicas); output identical for any count"},
        {"ckpt_every", "10", "write a checkpoint every this many bins"},
        {"stop_after", "0", "stop after this many sweeps, thermalization included, with a checkpoint (0 = run to the end)"},
        {"resume", "0", "1 = continue the run folder `out` from its checkpoint"},
        {"allow_dirty", "0", "1 = allow a build with uncommitted changes (outputs flagged dirty)"}};
    const std::string usage =
        "qmc-tfim: stochastic series expansion for (random-)transverse-field Ising models, with replica exchange in\n"
        "temperature. Writes manifest.json, disorder.json, bins.jsonl, summary.csv, thermo.csv (E, C, M, dMdT, ... per\n"
        "site with errors), pt.csv, frozen.csv into out=<folder>.\n"
        "  qmc-tfim cluster=pyrochlore:L=2 Jzz=1 h=0.5 dist=delta value=0.3 Tmin=0.05 Tmax=1 nT=12 seed=1 out=runs/x";
    std::map<std::string, std::string> a, cli;
    if (const int rc = parse_command_line(argc, argv, "qmc-tfim", usage, spec, a, cli); rc >= 0) return rc;
    try {
        std::cout << build_line("qmc-tfim") << std::endl;
        apply_config_and_command_line(a, cli, spec);
        if (a["out"].empty()) throw std::runtime_error("out=<run folder> is required");
        const Cluster cl = Cluster::named(a["cluster"]);
        const int N = cl.n;
        const double Jzz = std::stod(a["Jzz"]), h = std::stod(a["h"]);
        const double J2 = std::stod(a["J2"]), J3a = std::stod(a["J3a"]), J3b = std::stod(a["J3b"]);
        if (!cl.is_pyrochlore() && (J2 != 0 || J3a != 0 || J3b != 0))
            throw std::runtime_error("J2, J3a, J3b: pyrochlore clusters only");
        const auto fv = parse_list(a["field"]);
        if (fv.size() != 3) throw std::runtime_error("field=x,y,z");
        const std::array<double, 3> field{fv[0], fv[1], fv[2]};
        const uint64_t dseed = std::stoull(a["disorder_seed"]), real = std::stoull(a["realization"]);
        const uint64_t seed = std::stoull(a["seed"]), stream = std::stoull(a["stream"]);
        const int64_t sweeps = std::stoll(a["sweeps"]), therm = std::stoll(a["therm"]), stop_after = std::stoll(a["stop_after"]);
        const int bl = std::stoi(a["bin"]), ckpt_every = std::max(1, std::stoi(a["ckpt_every"])), threads = std::max(1, std::stoi(a["threads"]));
        const bool resume = a["resume"] == "1", pt = a["pt"] == "1", anneal = a["anneal"] == "1";

        // temperatures: ascending, slot 0 = lowest T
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

        // disorder and model
        DisorderSpec ds;
        ds.dist = a["dist"]; ds.W = std::stod(a["W"]); ds.cutoff = std::stod(a["cutoff"]); ds.mean = std::stod(a["mean"]);
        ds.sigma = std::stod(a["sigma"]); ds.lo = std::stod(a["lo"]); ds.hi = std::stod(a["hi"]); ds.value = std::stod(a["value"]);
        std::vector<double> delta;
        if (!a["delta_file"].empty()) {
            std::ifstream in(a["delta_file"]);
            double x;
            while (in >> x) delta.push_back(x);
            if ((int)delta.size() != N) throw std::runtime_error("delta_file must hold one Delta per site");
        } else delta = draw_disorder(ds, N, dseed, real);
        Model model(N);
        IsingMeasure meas;
        std::vector<std::vector<int>> plaqs;
        if (cl.is_pyrochlore()) {
            model = pyrochlore_rtfim(cl, Jzz, h, field, delta, J2, J3a, J3b);
            meas = pyrochlore_rtfim_measure(cl, field, J2, J3a, J3b);
            if (a["plaq"] == "tet") for (const auto& t : cl.tets) plaqs.push_back({t[0], t[1], t[2], t[3]});
            else if (a["plaq"] != "bond") throw std::runtime_error("plaq=tet|bond");
        } else {
            std::vector<std::vector<int>> b, s;
            for (const Bond& x : cl.bonds(1)) b.push_back({x.i, x.j});
            model.add("zz", b, std::vector<double>(b.size(), Jzz));
            std::vector<double> hz(N, -h), hx(N);
            for (int i = 0; i < N; ++i) { s.push_back({i}); hx[i] = delta[i] / 2; }
            if (h != 0) model.add("hz", s, hz);
            model.add("hx", s, hx);
            int nsub = 0;
            for (int x : cl.sub) nsub = std::max(nsub, x + 1);
            meas.group = cl.sub;
            for (int g = 0; g < nsub; ++g) meas.group_names.push_back(std::to_string(g));
        }
        const IsingTables tab(model, plaqs, meas, std::stod(a["eps"]), a["tet_pairs"] == "1");
        const auto names = tab.obs_names();
        auto idx = [&](const std::string& nm) { return int(std::find(names.begin(), names.end(), nm) - names.begin()); };
        const int nobs = (int)names.size(), iN = idx("n"), iN2 = idx("n2"), iE = idx("E"), iM = idx("M"), iMn = idx("Mn");
        std::cout << tab.summary() << "\n";

        RunFolder rf(a["out"], resume, a["allow_dirty"] == "1");
        std::string cfg;                                          // what a resume must match
        for (auto& [k, v] : a)
            if (k != "resume" && k != "stop_after" && k != "threads" && k != "allow_dirty" && k != "ckpt_every" &&
                k != "config" && !((k == "J2" || k == "J3a" || k == "J3b") && std::stod(v) == 0))  // older runs resume
                cfg += k + "=" + v + "\n";
        const uint64_t cfg_hash = Checkpoint::fnv(cfg + model.canonical());

        Slots<SseIsing> R;     // per temperature, each on its own cache lines (qmc/slots.hpp)
        Slots<Rng> rng;
        for (int k = 0; k < nT; ++k) { R.emplace_back(tab, 1.0 / Ts[k]); rng.emplace_back(seed, (stream << 20) + k); }
        Rng ptr(seed, (stream << 20) + 0xFFFFF);
        std::vector<std::vector<Observable>> obs(nT);
        for (auto& v : obs) for (auto& nm : names) v.emplace_back(nm, bl);
        std::vector<std::vector<std::vector<double>>> allbins(nT);   // [slot][bin][obs]
        std::vector<int> walker(nT), dir(nT, 0);
        std::vector<uint64_t> sw_try(nT, 0), sw_acc(nT, 0), visits(nT, 0), up_visits(nT, 0), grow_meas(nT, 0);
        // frozen-site diagnostic: moved[k][i] = site i changed (flip operator or new state) during the measurement;
        // seen[k][i] = its state at the last measured sweep (empty before the first one)
        std::vector<std::vector<uint8_t>> moved(nT, std::vector<uint8_t>(N, 0)), seen(nT);
        auto track = [&](int k) {
            const SseIsing& r = R[k];
            auto& mv = moved[k];
            if (seen[k].empty()) seen[k] = r.spin;
            else
                for (int i = 0; i < N; ++i)
                    if (r.spin[i] != seen[k][i]) { mv[i] = 1; seen[k][i] = r.spin[i]; }
            for (int32_t op : r.ops)
                if (op && tab.is_site(op) && ((op - 1) & 1)) mv[(op - 1) >> 1] = 1;
        };
        uint64_t round_trips = 0;
        int64_t step = 0;
        uint64_t bins_written = 0;
        for (int k = 0; k < nT; ++k) walker[k] = k;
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
                const auto st = c.get_vec<uint64_t>(p + "stats");
                R[k].grow_events = st.at(0); R[k].line_try = st.at(1); R[k].line_acc = st.at(2);
                R[k].clusters = st.at(3); R[k].clusters_flipped = st.at(4);
                R[k].cluster_legs = c.get_val<double>(p + "cluster_legs");
                for (auto& o : obs[k]) c.get_obs(p + o.name, o);
                moved[k] = c.get_vec<uint8_t>(p + "moved");
                seen[k] = c.get_vec<uint8_t>(p + "seen");
                const auto flat = c.get_vec<double>(p + "bins");
                allbins[k].clear();
                for (size_t b = 0; b + nobs <= flat.size(); b += nobs) allbins[k].emplace_back(flat.begin() + b, flat.begin() + b + nobs);
            }
            c.get_rng("ptrng", ptr);
            walker = c.get_vec<int>("walker"); dir = c.get_vec<int>("dir");
            sw_try = c.get_vec<uint64_t>("sw_try"); sw_acc = c.get_vec<uint64_t>("sw_acc");
            visits = c.get_vec<uint64_t>("visits"); up_visits = c.get_vec<uint64_t>("up_visits");
            grow_meas = c.get_vec<uint64_t>("grow_meas");
            round_trips = c.get_val<uint64_t>("round_trips");
            step = c.get_val<int64_t>("step");
            bins_written = c.get_val<uint64_t>("bins_written");
            rf.truncate_bins(bins_written);
        } else {
            for (int k = 0; k < nT; ++k) R[k].randomize(rng[k]);
            std::ostringstream d;
            d << "{\"dist\": " << json_str(ds.dist) << ", \"W\": " << json_num(ds.W) << ", \"cutoff\": " << json_num(ds.cutoff)
              << ", \"mean\": " << json_num(ds.mean) << ", \"sigma\": " << json_num(ds.sigma) << ", \"lo\": " << json_num(ds.lo)
              << ", \"hi\": " << json_num(ds.hi) << ", \"value\": " << json_num(ds.value) << ", \"delta_file\": "
              << json_str(a["delta_file"]) << ", \"disorder_seed\": " << dseed << ", \"realization\": " << real << ", \"delta\": [";
            for (int i = 0; i < N; ++i) d << (i ? ", " : "") << json_num(delta[i]);
            d << "]}\n";
            RunFolder::write_atomic(rf.dir / "disorder.json", d.str());
        }
        std::ostringstream man;
        man << "{\"program\": \"qmc-tfim\", \"build\": " << build_json() << ", \"rng\": {\"algorithm\": " << json_str(rng_name())
            << ", \"master_seed\": " << seed << ", \"stream\": " << stream << ", \"slot_streams\": \"(stream << 20) + slot\", "
            << "\"pt_stream\": \"(stream << 20) + 0xFFFFF\"}, \"config\": {";
        bool first = true;
        for (auto& [k, v] : a) { man << (first ? "" : ", ") << json_str(k) << ": " << json_str(v); first = false; }
        man << "}, \"cluster\": {\"spec\": " << json_str(a["cluster"]) << ", \"n\": " << N << "}, \"model_hash\": "
            << json_str(model.hash()) << ", \"engine\": " << json_str(tab.summary()) << ", \"temperatures\": [";
        for (int k = 0; k < nT; ++k) man << (k ? ", " : "") << json_num(Ts[k]);
        man << "], \"observables\": [";
        for (int o = 0; o < nobs; ++o) man << (o ? ", " : "") << json_str(names[o]);
        man << "], \"units\": \"E, Ex per site; M = (4/N) sum (n.z) S^z per tetrahedron (pyrochlore) or per site; E<class> per "
               "tetrahedron (N/2) or per site; Sz<g>, Sx<g> per site of group g\", \"host\": " << json_str(hostname())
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
                c.put_vec(p + "stats", std::vector<uint64_t>{R[k].grow_events, R[k].line_try, R[k].line_acc, R[k].clusters,
                                                             R[k].clusters_flipped});
                c.put_val(p + "cluster_legs", R[k].cluster_legs);
                for (auto& o : obs[k]) c.put_obs(p + o.name, o);
                c.put_vec(p + "moved", moved[k]);
                c.put_vec(p + "seen", seen[k]);
                std::vector<double> flat;
                for (auto& b : allbins[k]) flat.insert(flat.end(), b.begin(), b.end());
                c.put_vec(p + "bins", flat);
            }
            c.put_rng("ptrng", ptr);
            c.put_vec("walker", walker); c.put_vec("dir", dir); c.put_vec("sw_try", sw_try); c.put_vec("sw_acc", sw_acc);
            c.put_vec("visits", visits); c.put_vec("up_visits", up_visits); c.put_vec("grow_meas", grow_meas);
            c.put_val("round_trips", round_trips); c.put_val("step", step); c.put_val("bins_written", bins_written);
            c.save(ck);
        };

        const int64_t total = therm + sweeps;
        const auto t_start = std::chrono::steady_clock::now();
        uint64_t replica_sweeps = 0;                 // done by this invocation (for the timing in the manifest)
        if (anneal && !resume) {        // cool down the ladder: slot k starts from slot k+1's thermalized configuration
            for (int k = nT - 1; k >= 0; --k) {
                if (k + 1 < nT) { R[k].spin = R[k + 1].spin; R[k].ops = R[k + 1].ops; R[k].n = R[k + 1].n; }
                for (int64_t s2 = 0; s2 < therm; ++s2) R[k].sweep(rng[k], true);
            }
            replica_sweeps += uint64_t(nT) * therm;
            step = therm;
            save();
        }
        Slots<std::vector<double>> sample(nT);
        while (step < total) {
            const bool measuring = step >= therm;
#pragma omp parallel for schedule(dynamic, 1) num_threads(threads)
            for (int k = 0; k < nT; ++k) {
                const uint64_t g0 = R[k].grow_events;
                R[k].sweep(rng[k], true);
                if (measuring) {
                    if (R[k].grow_events != g0) ++grow_meas[k];
                    R[k].measure(sample[k]);
                    track(k);
                }
            }
            if (measuring)
                for (int k = 0; k < nT; ++k)
                    for (int o = 0; o < nobs; ++o) obs[k][o].add(sample[k][o]);
            if (pt && nT > 1) {
                for (int k = int(step & 1); k + 1 < nT; k += 2) {
                    const double lr = double(R[k].n - R[k + 1].n) * std::log(R[k + 1].beta / R[k].beta);
                    ++sw_try[k];
                    if (lr >= 0 || ptr.uniform() < std::exp(lr)) {
                        ++sw_acc[k];
                        R[k].swap_config(R[k + 1]);
                        std::swap(walker[k], walker[k + 1]);
                    }
                }
                for (int k = 0; k < nT; ++k) {                 // dir[w] = +1: last end visited was the lowest T
                    const int w = walker[k];
                    if (k == 0) { if (dir[w] == -1) ++round_trips; dir[w] = 1; }
                    if (k == nT - 1) dir[w] = -1;
                    ++visits[k];
                    if (dir[w] == 1) ++up_visits[k];
                }
            }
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
            if ((new_bins && bins_written % ckpt_every == 0) || step == therm || step == stop_after || step == total) save();
            if (step == stop_after && step < total) {
                std::cout << "stopped after " << step << " steps (stop_after); resume=1 continues\n";
                return 0;
            }
        }
        for (int k = 0; k < nT; ++k) {
            const std::string e = R[k].check();
            if (!e.empty()) throw std::runtime_error("self-test failed at T=" + std::to_string(Ts[k]) + ": " + e);
        }

        // summaries
        std::vector<int> nfrozen(nT, 0);
        std::ostringstream S, W, P, Z;
        Z << "slot,T,site,Delta,Sz\n";
        for (int k = 0; k < nT; ++k)
            if (!seen[k].empty())
                for (int i = 0; i < N; ++i)
                    if (!moved[k][i]) {
                        ++nfrozen[k];
                        Z << k << "," << json_num(Ts[k]) << "," << i << "," << json_num(delta[i]) << ","
                          << (seen[k][i] ? "0.5" : "-0.5") << "\n";
                    }
        S << "slot,T,observable,mean,error,error_source,tau_int,n_samples,flags\n";
        W << "T";
        for (auto& nm : names) W << "," << nm << ",d" << nm;
        W << ",C,dC,dMdT,ddMdT,flags\n";
        const std::string dirty = build_dirty() ? "dirty" : "";
        for (int k = 0; k < nT; ++k) {
            const double beta = 1.0 / Ts[k];
            const auto& B = allbins[k];
            std::string wflags;
            auto addflag = [](std::string& f, const std::string& x) { if (!x.empty()) f += (f.empty() ? "" : ";") + x; };
            // first vs second half of the bins
            for (int o : {iE, iM}) {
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
            if (nfrozen[k]) addflag(wflags, "frozen:" + std::to_string(nfrozen[k]));
            addflag(wflags, dirty);
            W << json_num(Ts[k]);
            for (int o = 0; o < nobs; ++o) {
                const Observable& x = obs[k][o];
                std::string f = x.plateau() ? "" : "no-plateau";
                addflag(f, dirty);
                S << k << "," << json_num(Ts[k]) << "," << x.name << "," << json_num(x.mean()) << "," << json_num(x.binned_error())
                  << ",bins," << json_num(x.tau_int()) << "," << x.count() << "," << f << "\n";
                W << "," << json_num(x.mean()) << "," << json_num(x.binned_error());
                if (!x.plateau() && (o == iE || o == iM)) addflag(wflags, "no-plateau:" + x.name);
            }
            const auto C = jackknife(B, [&](const std::vector<double>& m) { return (m[iN2] - m[iN] * m[iN] - m[iN]) / N; });
            const auto D = jackknife(B, [&](const std::vector<double>& m) { return -beta * (m[iMn] - m[iM] * m[iN]); });
            for (auto [nm, v] : {std::pair<const char*, std::pair<double, double>>{"C", C}, {"dMdT", D}})
                S << k << "," << json_num(Ts[k]) << "," << nm << "," << json_num(v.first) << "," << json_num(v.second)
                  << ",jackknife32,," << obs[k][0].count() << "," << dirty << "\n";
            W << "," << json_num(C.first) << "," << json_num(C.second) << "," << json_num(D.first) << "," << json_num(D.second)
              << "," << wflags << "\n";
        }
        P << "slot,T,swap_acc_with_next,flow_up_fraction,visits,line_acc,cluster_flip,mean_cluster_legs,cutoff,n_mean,"
             "frozen_sites\n";
        for (int k = 0; k < nT; ++k) {
            const auto& r = R[k];
            P << k << "," << json_num(Ts[k]) << "," << json_num(k + 1 < nT && sw_try[k] ? double(sw_acc[k]) / sw_try[k] : NAN)
              << "," << json_num(visits[k] ? double(up_visits[k]) / visits[k] : NAN) << "," << visits[k] << ","
              << json_num(r.line_try ? double(r.line_acc) / r.line_try : NAN) << ","
              << json_num(r.clusters ? double(r.clusters_flipped) / r.clusters : NAN) << ","
              << json_num(r.clusters ? r.cluster_legs / r.clusters : NAN) << "," << r.ops.size() << "," << json_num(obs[k][0].mean())
              << "," << nfrozen[k] << "\n";
        }
        // finite differences between neighbouring temperatures (low noise at low T; O(dT^2) bias; errors assume
        // independent slots, which holds without accepted swaps)
        std::ostringstream F;
        F << "T_mid,T_lo,T_hi,C_fd,dC_fd,dMdT_fd,ddMdT_fd\n";
        for (int k = 0; k + 1 < nT; ++k) {
            const double dT = Ts[k + 1] - Ts[k];
            const auto& a0 = obs[k];
            const auto& a1 = obs[k + 1];
            F << json_num(0.5 * (Ts[k] + Ts[k + 1])) << "," << json_num(Ts[k]) << "," << json_num(Ts[k + 1]) << ","
              << json_num((a1[iE].mean() - a0[iE].mean()) / dT) << ","
              << json_num(std::hypot(a1[iE].binned_error(), a0[iE].binned_error()) / dT) << ","
              << json_num((a1[iM].mean() - a0[iM].mean()) / dT) << ","
              << json_num(std::hypot(a1[iM].binned_error(), a0[iM].binned_error()) / dT) << "\n";
        }
        RunFolder::write_atomic(rf.dir / "thermo_fd.csv", F.str());
        RunFolder::write_atomic(rf.dir / "summary.csv", S.str());
        RunFolder::write_atomic(rf.dir / "thermo.csv", W.str());
        RunFolder::write_atomic(rf.dir / "pt.csv", P.str());
        RunFolder::write_atomic(rf.dir / "frozen.csv", Z.str());
        const double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
        rf.write_manifest(man.str() + ", \"status\": \"complete\", \"steps_done\": " + std::to_string(step) +
                          ", \"round_trips\": " + std::to_string(round_trips) + ", \"elapsed_seconds\": " + json_num(el) +
                          ", \"threads\": " + std::to_string(threads) + ", \"sweeps_per_second\": " +
                          json_num(replica_sweeps / el) + "}\n");
        std::printf("%-9s %-14s %-11s %-14s %-11s %-14s %-11s %s\n", "T", "E", "dE", "C", "dC", "M", "dM", "flags");
        std::istringstream wr(W.str());
        std::string line;
        std::getline(wr, line);
        for (int k = 0; k < nT; ++k) {
            const auto& o = obs[k];
            const auto C = jackknife(allbins[k], [&](const std::vector<double>& m) { return (m[iN2] - m[iN] * m[iN] - m[iN]) / N; });
            std::printf("%-9.5g %-14.8g %-11.3g %-14.8g %-11.3g %-14.8g %-11.3g\n", Ts[k], o[iE].mean(), o[iE].binned_error(),
                        C.first, C.second, o[iM].mean(), o[iM].binned_error());
        }
        if (pt && nT > 1) std::printf("round trips: %llu\n", (unsigned long long)round_trips);
    } catch (const std::exception& e) {
        std::cerr << "qmc-tfim: " << e.what() << "\n";
        return 1;
    }
    return 0;
}
