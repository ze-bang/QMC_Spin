// Minimal JSON reader (RFC 8259 values: object, array, string, number, true, false, null) for model files. Strings
// keep \uXXXX escapes below 0x80 as characters and replace others by '?' (model files use ASCII keys and operator
// names). Errors throw std::runtime_error with the byte offset.
#pragma once
#include <cctype>
#include <cstdlib>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace qmc {

struct Json {
    enum Kind { Null, Bool, Number, String, Array, Object } kind = Null;
    bool b = false;
    double num = 0;
    std::string str;
    std::vector<Json> arr;
    std::vector<std::pair<std::string, Json>> obj;   // keys in file order

    bool is_null() const { return kind == Null; }
    bool is_num() const { return kind == Number; }
    bool is_str() const { return kind == String; }
    bool is_arr() const { return kind == Array; }
    bool is_obj() const { return kind == Object; }
    bool has(const std::string& k) const {
        for (auto& [kk, v] : obj) if (kk == k) return true;
        return false;
    }
    const Json& at(const std::string& k) const {
        for (auto& [kk, v] : obj) if (kk == k) return v;
        throw std::runtime_error("json: missing key '" + k + "'");
    }
    const Json& operator[](size_t i) const {
        if (i >= arr.size()) throw std::runtime_error("json: index out of range");
        return arr[i];
    }
    size_t size() const { return kind == Array ? arr.size() : obj.size(); }
    double number(const std::string& what = "value") const {
        if (kind != Number) throw std::runtime_error("json: " + what + " is not a number");
        return num;
    }
    const std::string& string(const std::string& what = "value") const {
        if (kind != String) throw std::runtime_error("json: " + what + " is not a string");
        return str;
    }

    static Json parse(const std::string& text) {
        size_t p = 0;
        Json v = value(text, p);
        ws(text, p);
        if (p != text.size()) fail(text, p, "trailing characters");
        return v;
    }

private:
    [[noreturn]] static void fail(const std::string&, size_t p, const std::string& m) {
        throw std::runtime_error("json: " + m + " at byte " + std::to_string(p));
    }
    static void ws(const std::string& t, size_t& p) {
        while (p < t.size() && (t[p] == ' ' || t[p] == '\n' || t[p] == '\t' || t[p] == '\r')) ++p;
    }
    static void expect(const std::string& t, size_t& p, const char* lit) {
        for (const char* c = lit; *c; ++c, ++p)
            if (p >= t.size() || t[p] != *c) fail(t, p, std::string("expected '") + lit + "'");
    }
    static std::string strval(const std::string& t, size_t& p) {
        if (t[p] != '"') fail(t, p, "expected a string");
        ++p;
        std::string s;
        while (true) {
            if (p >= t.size()) fail(t, p, "unterminated string");
            const char c = t[p++];
            if (c == '"') break;
            if (c != '\\') { s += c; continue; }
            if (p >= t.size()) fail(t, p, "bad escape");
            const char e = t[p++];
            switch (e) {
                case '"': s += '"'; break;
                case '\\': s += '\\'; break;
                case '/': s += '/'; break;
                case 'b': s += '\b'; break;
                case 'f': s += '\f'; break;
                case 'n': s += '\n'; break;
                case 'r': s += '\r'; break;
                case 't': s += '\t'; break;
                case 'u': {
                    if (p + 4 > t.size()) fail(t, p, "bad \\u escape");
                    const long u = std::strtol(t.substr(p, 4).c_str(), nullptr, 16);
                    p += 4;
                    s += u < 0x80 ? char(u) : '?';
                    break;
                }
                default: fail(t, p, "bad escape");
            }
        }
        return s;
    }
    static Json value(const std::string& t, size_t& p) {
        ws(t, p);
        if (p >= t.size()) fail(t, p, "unexpected end");
        Json v;
        const char c = t[p];
        if (c == '{') {
            v.kind = Object;
            ++p; ws(t, p);
            if (p < t.size() && t[p] == '}') { ++p; return v; }
            while (true) {
                ws(t, p);
                std::string k = strval(t, p);
                ws(t, p);
                if (p >= t.size() || t[p] != ':') fail(t, p, "expected ':'");
                ++p;
                v.obj.emplace_back(std::move(k), value(t, p));
                ws(t, p);
                if (p < t.size() && t[p] == ',') { ++p; continue; }
                if (p < t.size() && t[p] == '}') { ++p; break; }
                fail(t, p, "expected ',' or '}'");
            }
        } else if (c == '[') {
            v.kind = Array;
            ++p; ws(t, p);
            if (p < t.size() && t[p] == ']') { ++p; return v; }
            while (true) {
                v.arr.push_back(value(t, p));
                ws(t, p);
                if (p < t.size() && t[p] == ',') { ++p; continue; }
                if (p < t.size() && t[p] == ']') { ++p; break; }
                fail(t, p, "expected ',' or ']'");
            }
        } else if (c == '"') {
            v.kind = String;
            v.str = strval(t, p);
        } else if (c == 't') { expect(t, p, "true"); v.kind = Bool; v.b = true; }
        else if (c == 'f') { expect(t, p, "false"); v.kind = Bool; v.b = false; }
        else if (c == 'n') { expect(t, p, "null"); v.kind = Null; }
        else if (c == '-' || std::isdigit((unsigned char)c)) {
            const char* s0 = t.c_str() + p;
            char* end = nullptr;
            v.num = std::strtod(s0, &end);
            if (end == s0) fail(t, p, "bad number");
            v.kind = Number;
            p += size_t(end - s0);
        } else fail(t, p, std::string("unexpected character '") + c + "'");
        return v;
    }
};

}  // namespace qmc
