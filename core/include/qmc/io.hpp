// Provenance, run folders and checkpoints.
#pragma once
#include <cstdint>
#include <cstring>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include <unistd.h>

#include "qmc/build_info.h"   // generated at build time: QMC_GIT_DESCRIBE, QMC_GIT_DIRTY, QMC_COMPILER, QMC_FLAGS
#include "qmc/observable.hpp"
#include "qmc/rng.hpp"

namespace qmc {

inline std::string json_str(const std::string& s) {
    std::string o = "\"";
    for (char c : s) {
        if (c == '"' || c == '\\') { o += '\\'; o += c; }
        else if (c == '\n') o += "\\n";
        else if ((unsigned char)c < 0x20) { char b[8]; std::snprintf(b, 8, "\\u%04x", c); o += b; }
        else o += c;
    }
    return o + "\"";
}
inline std::string json_num(double x) {
    if (!std::isfinite(x)) return "null";
    char b[32];
    std::snprintf(b, sizeof b, "%.17g", x);
    return b;
}
inline std::string now_iso() {
    char b[32];
    std::time_t t = std::time(nullptr);
    std::strftime(b, sizeof b, "%Y-%m-%dT%H:%M:%SZ", std::gmtime(&t));
    return b;
}
inline std::string build_line(const std::string& prog) {
    return "# build: " + prog + " commit=" + QMC_GIT_DESCRIBE + " compiler=" + QMC_COMPILER + " flags=" + QMC_FLAGS;
}
inline bool build_dirty() { return QMC_GIT_DIRTY != 0; }
inline std::string build_json() {
    return std::string("{\"commit\": ") + json_str(QMC_GIT_DESCRIBE) + ", \"dirty\": " + (build_dirty() ? "true" : "false") +
           ", \"compiler\": " + json_str(QMC_COMPILER) + ", \"flags\": " + json_str(QMC_FLAGS) + "}";
}

// One run = one folder, never overwritten: manifest.json, bins.jsonl (append-only), summary.csv, checkpoint/.
class RunFolder {
public:
    std::filesystem::path dir;
    RunFolder(const std::string& path, bool resume, bool allow_dirty) : dir(path) {
        if (build_dirty() && !allow_dirty)
            throw std::runtime_error("this build is dirty (" + std::string(QMC_GIT_DESCRIBE) +
                                     "): commit first, or pass allow_dirty=1 to stamp every output 'dirty'");
        const bool exists = std::filesystem::exists(dir / "manifest.json");
        if (exists && !resume) throw std::runtime_error("run folder " + path + " exists: refusing to overwrite (resume=1 continues it)");
        if (!exists && resume) throw std::runtime_error("resume=1 but " + path + " has no manifest.json");
        std::filesystem::create_directories(dir / "checkpoint");
    }
    void write_manifest(const std::string& json) const { write_atomic(dir / "manifest.json", json); }
    // bins.jsonl: drop lines beyond the checkpointed count (a killed run may have written more), then append
    void truncate_bins(uint64_t keep_lines) const {
        std::ifstream in(dir / "bins.jsonl");
        std::string line, kept;
        for (uint64_t k = 0; k < keep_lines && std::getline(in, line); ++k) kept += line + "\n";
        write_atomic(dir / "bins.jsonl", kept);
    }
    void append_bins(const std::string& lines) const {
        std::ofstream o(dir / "bins.jsonl", std::ios::app);
        o << lines;
    }
    void write_summary(const std::vector<Observable>& obs) const {
        std::ostringstream s;
        s << "observable,mean,error,error_source,tau_int,n_samples,flags\n";
        for (const auto& o : obs) {
            std::string flags = o.plateau() ? "" : "no-plateau";
            if (build_dirty()) flags += flags.empty() ? "dirty" : ";dirty";
            s << o.name << "," << json_num(o.mean()) << "," << json_num(o.binned_error()) << ",bins," << json_num(o.tau_int())
              << "," << o.count() << "," << flags << "\n";
        }
        write_atomic(dir / "summary.csv", s.str());
    }
    static void write_atomic(const std::filesystem::path& p, const std::string& data) {
        const auto tmp = p.string() + ".tmp";
        { std::ofstream o(tmp, std::ios::binary | std::ios::trunc); o << data; if (!o) throw std::runtime_error("write failed: " + tmp); }
        std::filesystem::rename(tmp, p);
    }
};

// Checkpoint: named binary blobs, magic + FNV-1a checksum, written atomically.
class Checkpoint {
public:
    std::map<std::string, std::string> blob;
    template <class T> void put(const std::string& k, const T* p, size_t n) { blob[k].assign((const char*)p, n * sizeof(T)); }
    template <class T> void put_vec(const std::string& k, const std::vector<T>& v) { put(k, v.data(), v.size()); }
    template <class T> void put_val(const std::string& k, const T& v) { put(k, &v, 1); }
    template <class T> std::vector<T> get_vec(const std::string& k) const {
        const std::string& b = blob.at(k);
        std::vector<T> v(b.size() / sizeof(T));
        if (!b.empty()) std::memcpy(v.data(), b.data(), b.size());
        return v;
    }
    template <class T> T get_val(const std::string& k) const { auto v = get_vec<T>(k); if (v.size() != 1) throw std::runtime_error("checkpoint: bad " + k); return v[0]; }
    bool has(const std::string& k) const { return blob.count(k) > 0; }

    void put_rng(const std::string& k, const Rng& r) { put(k, r.s.data(), 4); }
    void get_rng(const std::string& k, Rng& r) const { auto v = get_vec<uint64_t>(k); for (int i = 0; i < 4; ++i) r.s[i] = v.at(i); }
    void put_obs(const std::string& k, const Observable& o) {
        put_vec(k + ".sum", o.sum); put_vec(k + ".sum2", o.sum2); put_vec(k + ".pend", o.pend);
        put_vec(k + ".cnt", o.cnt); put_vec(k + ".has", o.has); put_vec(k + ".done", o.done_bins);
        put_val(k + ".acc", o.bin_acc); put_val(k + ".fill", o.bin_fill);
    }
    void get_obs(const std::string& k, Observable& o) const {
        o.sum = get_vec<double>(k + ".sum"); o.sum2 = get_vec<double>(k + ".sum2"); o.pend = get_vec<double>(k + ".pend");
        o.cnt = get_vec<uint64_t>(k + ".cnt"); o.has = get_vec<char>(k + ".has"); o.done_bins = get_vec<double>(k + ".done");
        o.bin_acc = get_val<double>(k + ".acc"); o.bin_fill = get_val<int>(k + ".fill");
    }

    void save(const std::filesystem::path& p) const {
        std::string d = "QMCCKPT1";
        auto u64 = [&](uint64_t x) { d.append((const char*)&x, 8); };
        u64(blob.size());
        for (const auto& [k, v] : blob) { u64(k.size()); d += k; u64(v.size()); d += v; }
        u64(fnv(d));
        RunFolder::write_atomic(p, d);
    }
    static Checkpoint load(const std::filesystem::path& p) {
        std::ifstream in(p, std::ios::binary);
        std::string d((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
        if (d.size() < 24 || d.compare(0, 8, "QMCCKPT1")) throw std::runtime_error("not a qmc checkpoint: " + p.string());
        uint64_t sum;
        std::memcpy(&sum, d.data() + d.size() - 8, 8);
        d.resize(d.size() - 8);
        if (sum != fnv(d)) throw std::runtime_error("checkpoint checksum mismatch: " + p.string());
        size_t at = 8;
        auto u64 = [&]() { uint64_t x; std::memcpy(&x, d.data() + at, 8); at += 8; return x; };
        Checkpoint c;
        for (uint64_t n = u64(); n--;) {
            const uint64_t kl = u64(); std::string k = d.substr(at, kl); at += kl;
            const uint64_t vl = u64(); c.blob[k] = d.substr(at, vl); at += vl;
        }
        return c;
    }
    static uint64_t fnv(const std::string& d) {
        uint64_t h = 1469598103934665603ULL;
        for (unsigned char c : d) { h ^= c; h *= 1099511628211ULL; }
        return h;
    }
};

inline std::string hostname() { char b[256] = {0}; gethostname(b, 255); return b; }
inline std::string env_or(const char* k, const char* dflt) { const char* v = std::getenv(k); return v ? v : dflt; }

}  // namespace qmc
