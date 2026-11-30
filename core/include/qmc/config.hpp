// Configuration files for the programs (`config=<file.toml>`): a flat TOML subset read into the same
// key=value map as the command line, which overrides it. Supported: `key = value` lines, `#` comments (outside
// strings), bare numbers and words, "double-quoted" and 'single-quoted' strings, true/false (-> 1/0) and one-line
// arrays [a, b, c] (-> "a,b,c"). Tables ([section]), inline tables and multi-line values are rejected with the line
// number, so a file never means something other than what it says.
#pragma once
#include <fstream>
#include <map>
#include <stdexcept>
#include <string>

namespace qmc {

inline std::string toml_trim(const std::string& s) {
    const auto a = s.find_first_not_of(" \t\r"), b = s.find_last_not_of(" \t\r");
    return a == std::string::npos ? "" : s.substr(a, b - a + 1);
}

inline std::string toml_strip_comment(const std::string& s) {
    char q = 0;
    for (size_t i = 0; i < s.size(); ++i) {
        if (q) { if (s[i] == q) q = 0; }
        else if (s[i] == '"' || s[i] == '\'') q = s[i];
        else if (s[i] == '#') return s.substr(0, i);
    }
    return s;
}

inline std::string toml_value(std::string v, const std::string& where) {
    v = toml_trim(v);
    if (v.empty()) throw std::runtime_error(where + ": empty value");
    if (v.front() == '"' || v.front() == '\'') {
        if (v.size() < 2 || v.back() != v.front()) throw std::runtime_error(where + ": unterminated string");
        return v.substr(1, v.size() - 2);
    }
    if (v.front() == '[') {
        if (v.back() != ']') throw std::runtime_error(where + ": arrays must be on one line");
        std::string in = v.substr(1, v.size() - 2), out, item;
        size_t at = 0;
        while (at <= in.size()) {
            const size_t c = in.find(',', at);
            item = toml_trim(in.substr(at, c == std::string::npos ? std::string::npos : c - at));
            if (!item.empty()) out += (out.empty() ? "" : ",") + toml_value(item, where);
            if (c == std::string::npos) break;
            at = c + 1;
        }
        return out;
    }
    if (v.front() == '{') throw std::runtime_error(where + ": inline tables are not supported");
    if (v == "true") return "1";
    if (v == "false") return "0";
    return v;
}

inline std::map<std::string, std::string> read_config(const std::string& path) {
    std::ifstream in(path);
    if (!in) throw std::runtime_error("cannot read config file " + path);
    std::map<std::string, std::string> out;
    std::string line;
    int no = 0;
    while (std::getline(in, line)) {
        ++no;
        const std::string where = path + ":" + std::to_string(no);
        line = toml_trim(toml_strip_comment(line));
        if (line.empty()) continue;
        if (line.front() == '[') throw std::runtime_error(where + ": tables are not supported (flat keys only)");
        const auto eq = line.find('=');
        if (eq == std::string::npos) throw std::runtime_error(where + ": expected key = value");
        const std::string k = toml_trim(line.substr(0, eq));
        if (k.empty() || k.find_first_of(" \t\"'.") != std::string::npos) throw std::runtime_error(where + ": bad key '" + k + "'");
        if (out.count(k)) throw std::runtime_error(where + ": key '" + k + "' given twice");
        out[k] = toml_value(line.substr(eq + 1), where);
    }
    return out;
}

}  // namespace qmc
