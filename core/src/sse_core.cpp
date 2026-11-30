// Shared SSE core (qmc/sse_core.hpp).
#include "qmc/sse_core.hpp"

namespace qmc {

void Alias::build(const std::vector<double>& w) {
    const size_t n = w.size();
    prob_.assign(n, 0.0);
    alias_.assign(n, 0);
    double tot = 0;
    for (double x : w) tot += x;
    if (n == 0 || !(tot > 0)) return;
    std::vector<double> q(n);
    std::vector<int> small, large;
    for (size_t k = 0; k < n; ++k) {
        q[k] = w[k] * n / tot;
        (q[k] < 1.0 ? small : large).push_back((int)k);
    }
    while (!small.empty() && !large.empty()) {
        const int s = small.back(), l = large.back();
        small.pop_back();
        prob_[s] = q[s];
        alias_[s] = l;
        q[l] -= 1.0 - q[s];
        if (q[l] < 1.0) { large.pop_back(); small.push_back(l); }
    }
    for (int k : large) { prob_[k] = 1.0; alias_[k] = k; }
    for (int k : small) { prob_[k] = 1.0; alias_[k] = k; }   // round-off leftovers
}

}  // namespace qmc
