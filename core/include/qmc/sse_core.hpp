// Operator-string core shared by the SSE engines (one SSE engine, two update families):
//   SseIsing (transverse-field Ising: site and plaquette operators, line and cluster updates; sse_ising.hpp) and
//   SseXxz (U(1) XXZ with longitudinal fields: bond operators, directed loops; sse_xxz.hpp).
// Both use a fixed-length operator string ops[0..M) (0 = identity) with n non-identity entries, the same diagonal
// update (alias proposal over the diagonal operator types, Metropolis insertion and removal), and the same adaptive
// cutoff M (grown with hysteresis, the operator order kept). Moving SseIsing onto these leaves its RNG calls and
// output bit-identical (tests/python/test_sse_core.py).
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

#include "qmc/rng.hpp"

namespace qmc {

// Walker/Vose alias table: draw k with probability w_k / sum(w) in O(1).
class Alias {
public:
    void build(const std::vector<double>& w);
    int draw(Rng& r) const { const int k = (int)r.below(prob_.size()); return r.uniform() < prob_[k] ? k : alias_[k]; }
    size_t size() const { return prob_.size(); }
private:
    std::vector<double> prob_;
    std::vector<int> alias_;
};

// Adaptive cutoff: grow when M < n + n/4 + 5 sqrt(n) + 20, to n + n/2 + 10 sqrt(n) + 100 (hysteresis, so that growth
// is rare once n is in equilibrium). Returns the new length, or 0 if no growth is needed.
inline int64_t sse_cutoff_target(int64_t M, int64_t n) {
    const double sn = std::sqrt(double(n));
    if ((double)M < n + n / 4 + 5 * sn + 20) return int64_t(n + n / 2 + 10 * sn + 100);
    return 0;
}

// Random z-basis state (0 = down, 1 = up) and an empty operator string of length max(cutoff, 16).
inline void sse_random_start(std::vector<uint8_t>& spin, std::vector<int32_t>& ops, int64_t& n, Rng& r, int64_t cutoff) {
    for (auto& s : spin) s = (uint8_t)r.below(2);
    ops.assign(std::max<int64_t>(cutoff, 16), 0);
    n = 0;
}

// Re-place the n operators of ops uniformly into a string of length len, keeping their order (selection sampling).
inline void sse_grow(std::vector<int32_t>& ops, int64_t n, int64_t len, Rng& r) {
    std::vector<int32_t> seq;
    seq.reserve(n);
    for (int32_t op : ops) if (op) seq.push_back(op);
    std::vector<int32_t> nw(len, 0);
    int64_t need = (int64_t)seq.size(), left = len;
    size_t q = 0;
    for (int64_t p = 0; p < len && need > 0; ++p, --left)
        if (r.uniform() * double(left) < double(need)) { nw[p] = seq[q++]; --need; }
    ops.swap(nw);
}

// One diagonal-update pass (Sandvik's fixed-length SSE). bL = beta * Lambda, Lambda = sum of the alias weights.
// An empty slot gets the diagonal operator codes[alias.draw()] with probability min(1, bL / (M - n)) times
// pol.accept(code, r) (the ratio W(state) / Wmax of that operator, drawn by the policy); a diagonal operator is removed
// with probability min(1, (M - n + 1) / bL); an off-diagonal operator only propagates the state (pol.propagate).
// Policy: bool offdiag(int32_t op) const; void propagate(int32_t op); bool accept(int32_t code, Rng& r); optionally
// void vertex(int64_t p, int32_t op), called for every operator the pass leaves in the string (at slot p), in string
// order, with the state just below it (before propagate for an off-diagonal one): SseXxz builds its vertex list there,
// in the same pass.
template <class Policy>
inline void sse_diagonal(std::vector<int32_t>& ops, int64_t& n, double bL, const Alias& alias,
                         const std::vector<int32_t>& codes, Rng& r, Policy& pol) {
    constexpr bool kVertex = requires(Policy& q, int64_t p, int32_t o) { q.vertex(p, o); };
    const int64_t M = (int64_t)ops.size();
    for (int64_t p = 0; p < M; ++p) {
        const int32_t op = ops[p];
        if (op == 0) {
            if (!(bL > 0)) continue;
            const double x = bL / double(M - n);
            if (x < 1 && r.uniform() >= x) continue;
            const int32_t code = codes[alias.draw(r)];
            if (pol.accept(code, r)) {
                ops[p] = code;
                ++n;
                if constexpr (kVertex) pol.vertex(p, code);
            }
        } else if (pol.offdiag(op)) {
            if constexpr (kVertex) pol.vertex(p, op);
            pol.propagate(op);
        } else {
            const double x = double(M - n + 1) / bL;
            if (x >= 1 || r.uniform() < x) { ops[p] = 0; --n; }
            else if constexpr (kVertex) pol.vertex(p, op);
        }
    }
}

}  // namespace qmc
