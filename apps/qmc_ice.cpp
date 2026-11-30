// qmc-ice: classical sampling of the pyrochlore ice manifold with the library's ice sampler. It exercises the shared
// layers end to end (RNG streams, run folder, bins.jsonl, checkpoint/resume, provenance) and measures the
// ice-manifold statistics that the quantum engines start from.
//   qmc-ice cluster=pyrochlore:L=2 sweeps=2000 therm=100 bin=10 seed=1 stream=0 sector=any out=runs/x
//           [ckpt_every=10] [stop_after=<sweeps>] [resume=1] [allow_dirty=1]
// sector=any samples all ice states (winding loops on); sector=a,b,c fixes the polarization (contractible loops only).
#include <cstdio>
#include <iostream>
#include <map>
#include <sstream>

#include "qmc/cli.hpp"
#include "qmc/io.hpp"
#include "qmc/lattice.hpp"

using namespace qmc;

int main(int argc, char** argv) {
    const std::vector<OptSpec> spec = {
        {"config", "", "flat TOML file with any of these keys (the command line overrides it)"},
        {"cluster", "pyrochlore:L=1", "pyrochlore cluster: pyrochlore:L=2 (16 L^3 sites), pyrochlore:N=32, ..."},
        {"sweeps", "1000", "measurement sweeps (N/2 loop moves each)"},
        {"therm", "100", "thermalization sweeps (not measured)"},
        {"bin", "10", "sweeps per bin of bins.jsonl"},
        {"seed", "1", "master seed of the random number streams"},
        {"stream", "0", "stream id: runs with the same seed and different streams are independent"},
        {"sector", "any", "any (all ice states) | a,b,c (fixed polarization sector)"},
        {"out", "", "run folder to create (required; never overwritten)"},
        {"ckpt_every", "10", "write a checkpoint every this many bins"},
        {"stop_after", "0", "stop after this many sweeps with a checkpoint (0 = run to the end)"},
        {"resume", "0", "1 = continue the run folder `out` from its checkpoint"},
        {"allow_dirty", "0", "1 = allow a build with uncommitted changes (outputs flagged dirty)"}};
    const std::string usage =
        "qmc-ice: classical sampling of the pyrochlore ice manifold (2-in-2-out states) with short-loop moves.\n"
        "Writes manifest.json, bins.jsonl, summary.csv into out=<folder>.\n"
        "  qmc-ice cluster=pyrochlore:L=2 sweeps=2000 therm=100 bin=10 seed=1 out=runs/x";
    std::map<std::string, std::string> a, cli;
    if (const int rc = parse_command_line(argc, argv, "qmc-ice", usage, spec, a, cli); rc >= 0) return rc;
    try {
        std::cout << build_line("qmc-ice") << std::endl;
        apply_config_and_command_line(a, cli, spec);
        if (a["out"].empty()) throw std::runtime_error("out=<run folder> is required");
        const Cluster cl = Cluster::named(a["cluster"]);
        const int N = cl.n, sweeps = std::stoi(a["sweeps"]), therm = std::stoi(a["therm"]), bl = std::stoi(a["bin"]);
        const int ckpt_every = std::stoi(a["ckpt_every"]), stop_after = std::stoi(a["stop_after"]);
        const uint64_t seed = std::stoull(a["seed"]), stream = std::stoull(a["stream"]);
        const bool resume = a["resume"] == "1", any = a["sector"] == "any";
        IVec3 sector{0, 0, 0};
        if (!any) std::sscanf(a["sector"].c_str(), "%d,%d,%d", &sector[0], &sector[1], &sector[2]);
        RunFolder rf(a["out"], resume, a["allow_dirty"] == "1");

        std::vector<Loop> hexes;
        for (auto& l : cl.loops(6)) if (l.type == 0) hexes.push_back(l);
        IceSampler ice(cl);
        Rng rng(seed, stream);
        std::vector<Observable> obs = {Observable("flip_hex", bl), Observable("P2_per_site", bl), Observable("q0", bl)};
        std::vector<int8_t> start;
        int sweep = 0;
        uint64_t bins_written = 0;
        const auto ck = rf.dir / "checkpoint" / "state.bin";
        if (resume) {
            Checkpoint c = Checkpoint::load(ck);
            c.get_rng("rng", rng);
            ice.spins = c.get_vec<int8_t>("spins");
            start = c.get_vec<int8_t>("start");
            for (auto& o : obs) c.get_obs(o.name, o);
            sweep = c.get_val<int>("sweep");
            bins_written = c.get_val<uint64_t>("bins_written");
            rf.truncate_bins(bins_written);
        } else {
            if (!ice.sample(rng, therm, any ? nullptr : &sector)) throw std::runtime_error("sector not reached");
            start = ice.spins;
        }
        std::ostringstream man;
        man << "{\"program\": \"qmc-ice\", \"build\": " << build_json() << ", \"rng\": {\"algorithm\": "
            << json_str(rng_name()) << ", \"master_seed\": " << seed << ", \"stream\": " << stream << "}, \"config\": {";
        bool first = true;
        for (auto& [k, v] : a) { man << (first ? "" : ", ") << json_str(k) << ": " << json_str(v); first = false; }
        man << "}, \"cluster\": {\"spec\": " << json_str(a["cluster"]) << ", \"n\": " << N << "}, \"host\": "
            << json_str(hostname()) << ", \"slurm_job_id\": " << json_str(env_or("SLURM_JOB_ID", "")) << ", \"written\": "
            << json_str(now_iso());
        rf.write_manifest(man.str() + ", \"status\": \"running\"}\n");

        const int per = std::max(1, N / 2);
        while (sweep < sweeps) {
            for (int m = 0; m < per; ++m) ice.loop_move(rng, any);
            ++sweep;
            const IVec3 P = ice.polarization();
            double q0 = 0;
            for (int s = 0; s < N; ++s) q0 += ice.spins[s] * start[s];
            obs[0].add(double(ice.n_flippable_hexagons(hexes)) / N);
            obs[1].add(double(P[0] * P[0] + P[1] * P[1] + P[2] * P[2]) / N);
            obs[2].add(q0 / N);
            if (!obs[0].done_bins.empty()) {
                std::ostringstream line;
                for (size_t b = 0; b < obs[0].done_bins.size(); ++b) {
                    line << "{\"bin\": " << bins_written++;
                    for (auto& o : obs) line << ", " << json_str(o.name) << ": " << json_num(o.done_bins[b]);
                    line << "}\n";
                }
                for (auto& o : obs) o.done_bins.clear();
                rf.append_bins(line.str());
                if (bins_written % ckpt_every == 0 || sweep == stop_after || sweep == sweeps) {
                    Checkpoint c;
                    c.put_rng("rng", rng); c.put_vec("spins", ice.spins); c.put_vec("start", start);
                    for (auto& o : obs) c.put_obs(o.name, o);
                    c.put_val("sweep", sweep); c.put_val("bins_written", bins_written);
                    c.save(ck);
                }
            }
            if (sweep == stop_after) {
                std::cout << "stopped after " << sweep << " sweeps (stop_after); resume=1 continues\n";
                return 0;
            }
        }
        rf.write_summary(obs);
        rf.write_manifest(man.str() + ", \"status\": \"complete\", \"sweeps_done\": " + std::to_string(sweep) + "}\n");
        for (auto& o : obs)
            std::printf("%-12s %.6f +- %.6f  tau_int %.2f%s\n", o.name.c_str(), o.mean(), o.binned_error(), o.tau_int(),
                        o.plateau() ? "" : "  [no-plateau]");
    } catch (const std::exception& e) {
        std::cerr << "qmc-ice: " << e.what() << "\n";
        return 1;
    }
    return 0;
}
