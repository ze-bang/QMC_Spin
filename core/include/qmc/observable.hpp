// Observable accumulator: logarithmic binning (error at every bin length 2^k) plus fixed-length bins that the run folder writes to bins.jsonl, so every error analysis can be redone.
#pragma once
#include <cmath>
#include <cstdint>
#include <string>
#include <vector>

namespace qmc {

class Observable {
public:
    std::string name;
    int bin_len = 1;
    std::vector<double> sum, sum2, pend;
    std::vector<uint64_t> cnt;
    std::vector<char> has;
    double bin_acc = 0;
    int bin_fill = 0;
    std::vector<double> done_bins;     // completed fixed-length bin means not yet flushed

    Observable(std::string n = "", int bl = 1) : name(std::move(n)), bin_len(bl) {}

    void add(double x) {
        push(0, x);
        bin_acc += x;
        if (++bin_fill == bin_len) { done_bins.push_back(bin_acc / bin_len); bin_acc = 0; bin_fill = 0; }
    }
    uint64_t count() const { return cnt.empty() ? 0 : cnt[0]; }
    double mean() const { return cnt.empty() ? NAN : sum[0] / cnt[0]; }
    int levels() const { return (int)cnt.size(); }
    // naive error of the mean from bins of length 2^k
    double error(int k) const {
        if (k >= levels() || cnt[k] < 2) return NAN;
        const double m = sum[k] / cnt[k], v = sum2[k] / cnt[k] - m * m;
        return std::sqrt(std::max(v, 0.0) / (cnt[k] - 1));
    }
    // last level with at least min_bins bins
    int top_level(uint64_t min_bins = 32) const {
        int k = -1;
        for (int l = 0; l < levels(); ++l) if (cnt[l] >= min_bins) k = l;
        return k;
    }
    double binned_error() const { const int k = top_level(); return k < 0 ? NAN : error(k); }
    double tau_int() const {
        const int k = top_level();
        if (k < 0 || !(error(0) > 0)) return NAN;
        const double r = error(k) / error(0);
        return 0.5 * r * r;
    }
    // plateau: the error at the two longest usable bin lengths agrees to 10 %
    bool plateau() const {
        const int k = top_level();
        if (k < 2) return false;
        return std::abs(error(k) - error(k - 1)) <= 0.1 * error(k);
    }

private:
    void push(size_t l, double x) {
        if (l >= cnt.size()) { sum.push_back(0); sum2.push_back(0); cnt.push_back(0); pend.push_back(0); has.push_back(0); }
        sum[l] += x; sum2[l] += x * x; ++cnt[l];
        if (has[l]) { has[l] = 0; push(l + 1, 0.5 * (pend[l] + x)); }
        else { has[l] = 1; pend[l] = x; }
    }
};

}  // namespace qmc
