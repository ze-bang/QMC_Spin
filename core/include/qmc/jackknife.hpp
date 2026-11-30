// Delete-a-block jackknife over measurement bins, using every bin.
//
// bins: rows of per-bin means of the raw observables (every bin covers the same number of sweeps); f: the estimator, a
// function of the raw means. The bins are grouped into B = min(nb, max_blocks) consecutive blocks whose sizes differ
// by at most one (the first nb % B blocks get one bin more). Returns {f(mean over all nb bins), error}, the error from
// the delete-a-group jackknife for unequal groups (Busing, Meijer and van der Leeden 1999): with h_j = nb / m_j and
// pseudo-values p_j = h_j f_all - (h_j - 1) f_(-j), var = (1/B) sum_j (p_j - p_bar)^2 / (h_j - 1), where
// p_bar = B f_all - sum_j (1 - m_j / nb) f_(-j). For equal blocks this is the usual (B - 1)/B sum (f_(-j) - mean)^2.
//
// Used by qmc-worm, qmc-sse (C, chiu) and qmc-tfim (C, dMdT). An earlier per-program version held nb / B bins per
// block and left out the last nb % B bins (40 bins: 8, 20 % of the data); this one uses every bin.
#pragma once
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <utility>
#include <vector>

namespace qmc {

template <class F>
std::pair<double, double> block_jackknife(const std::vector<std::vector<double>>& bins, F f, size_t max_blocks = 32) {
    const size_t nb = bins.size();
    if (nb == 0) return {NAN, NAN};
    if (nb < 2) return {f(bins[0]), NAN};
    const size_t nobs = bins[0].size(), B = std::min(nb, std::max<size_t>(2, max_blocks)), per = nb / B, rem = nb % B;
    std::vector<std::vector<double>> blk(B, std::vector<double>(nobs, 0.0));
    std::vector<size_t> m(B);
    std::vector<double> tot(nobs, 0.0);
    size_t b = 0;
    for (size_t j = 0; j < B; ++j) {
        m[j] = per + (j < rem ? 1 : 0);
        for (size_t i = 0; i < m[j]; ++i, ++b)
            for (size_t o = 0; o < nobs; ++o) { blk[j][o] += bins[b][o]; tot[o] += bins[b][o]; }
    }
    std::vector<double> mean(nobs), loo(nobs);
    for (size_t o = 0; o < nobs; ++o) mean[o] = tot[o] / double(nb);
    const double full = f(mean);
    std::vector<double> fj(B), h(B);
    double pbar = double(B) * full;
    for (size_t j = 0; j < B; ++j) {
        for (size_t o = 0; o < nobs; ++o) loo[o] = (tot[o] - blk[j][o]) / double(nb - m[j]);
        fj[j] = f(loo);
        h[j] = double(nb) / double(m[j]);
        pbar -= (1.0 - double(m[j]) / double(nb)) * fj[j];
    }
    double v = 0;
    for (size_t j = 0; j < B; ++j) {
        const double p = h[j] * full - (h[j] - 1.0) * fj[j];
        v += (p - pbar) * (p - pbar) / (h[j] - 1.0);
    }
    return {full, std::sqrt(v / double(B))};
}

}  // namespace qmc
