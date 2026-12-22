// Options of the qmc-* programs: one table per program (key, default, meaning with units) drives
//   --help / -h      every key with its default and meaning;
//   --version        the build line;
//   key=value        command-line options; an unknown key is refused with the closest known key ("did you mean");
//   config=<file>    a flat TOML file (qmc/config.hpp) with the same keys; the command line overrides it.
// The options end up in one key -> value map holding every key of the table (defaults filled in), which the programs
// record in manifest.json.
#pragma once
#include <algorithm>
#include <cctype>
#include <iostream>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "qmc/config.hpp"
#include "qmc/io.hpp"

namespace qmc {

struct OptSpec {
    std::string key, dflt, help;
};

inline size_t edit_distance(const std::string& a, const std::string& b) {
    std::vector<size_t> row(b.size() + 1);
    for (size_t j = 0; j <= b.size(); ++j) row[j] = j;
    for (size_t i = 1; i <= a.size(); ++i) {
        size_t diag = row[0];
        row[0] = i;
        for (size_t j = 1; j <= b.size(); ++j) {
            const size_t up = row[j];
            const bool same = std::tolower((unsigned char)a[i - 1]) == std::tolower((unsigned char)b[j - 1]);
            row[j] = std::min({row[j] + 1, row[j - 1] + 1, diag + (same ? 0 : 1)});
            diag = up;
        }
    }
    return row[b.size()];
}

// "unknown option 'Jxx' (did you mean 'Jxy'?)": the closest keys within edit distance max(2, |key|/3)
inline std::string unknown_key_message(const std::string& key, const std::vector<OptSpec>& spec, const std::string& where) {
    size_t best = std::string::npos;
    std::vector<std::string> near;
    for (const auto& o : spec) {
        const size_t d = edit_distance(key, o.key);
        if (d < best) { best = d; near.clear(); }
        if (d == best) near.push_back(o.key);
    }
    std::string m = where + "unknown option '" + key + "'";
    if (best <= std::max<size_t>(2, key.size() / 3) && !near.empty()) {
        m += " (did you mean ";
        for (size_t i = 0; i < near.size(); ++i) m += (i ? " or '" : "'") + near[i] + "'";
        m += "?)";
    }
    return m + "; --help lists the options";
}

// A comma-separated list of numbers ("0.5,1,2"; empty items are skipped), e.g. T= and field=.
inline std::vector<double> parse_list(const std::string& s) {
    std::vector<double> v;
    std::stringstream ss(s);
    std::string x;
    while (std::getline(ss, x, ',')) if (!x.empty()) v.push_back(std::stod(x));
    return v;
}

inline void print_help(const std::string& prog, const std::string& usage, const std::vector<OptSpec>& spec) {
    std::cout << usage << "\n\nOptions (key=value; a config=<file.toml> file may set the same keys, the command line "
                          "overrides it):\n";
    size_t w = 0;
    for (const auto& o : spec) w = std::max(w, o.key.size() + o.dflt.size() + 1);
    for (const auto& o : spec) {
        const std::string kd = o.key + "=" + o.dflt;
        std::cout << "  " << kd << std::string(w + 2 - kd.size(), ' ') << o.help << "\n";
    }
    std::cout << "\n" << prog << " --version prints the build; every run folder records it in manifest.json.\n";
}

// Fills `a` with every key's default and `cli` with the command-line options. Returns -1 to go on, or the exit code
// (0 after --help or --version, 2 for a malformed or unknown argument).
inline int parse_command_line(int argc, char** argv, const std::string& prog, const std::string& usage,
                              const std::vector<OptSpec>& spec, std::map<std::string, std::string>& a,
                              std::map<std::string, std::string>& cli) {
    for (const auto& o : spec) a[o.key] = o.dflt;
    for (int i = 1; i < argc; ++i) {
        const std::string s = argv[i];
        if (s == "--help" || s == "-h" || s == "help") { print_help(prog, usage, spec); return 0; }
        if (s == "--version") { std::cout << build_line(prog) << "\n"; return 0; }
        const auto eq = s.find('=');
        if (eq == std::string::npos) {
            std::cerr << prog << ": bad argument '" << s << "' (options are key=value; --help lists them)\n";
            return 2;
        }
        const std::string k = s.substr(0, eq);
        if (!a.count(k)) { std::cerr << prog << ": " << unknown_key_message(k, spec, "") << "\n"; return 2; }
        cli[k] = s.substr(eq + 1);
    }
    return -1;
}

// Applies config=<file> (if given on the command line) and then the command line to `a`.
inline void apply_config_and_command_line(std::map<std::string, std::string>& a,
                                          const std::map<std::string, std::string>& cli,
                                          const std::vector<OptSpec>& spec) {
    const auto c = cli.find("config");
    if (c != cli.end() && !c->second.empty()) {
        for (auto& [k, v] : read_config(c->second)) {
            if (!a.count(k) || k == "config") throw std::runtime_error(unknown_key_message(k, spec, c->second + ": "));
            a[k] = v;
        }
    }
    for (auto& [k, v] : cli) a[k] = v;
}

}  // namespace qmc
