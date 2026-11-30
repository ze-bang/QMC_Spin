"""Tests of per-seed means against references (qmc_suite.analysis: hotelling_vs_ref, hotelling_two_sample,
combine_p), the acceptance rule of the validation suite (docs/validation.md).

With E, G_same and G_cross of the same runs correlated at |r| ~ 0.9-0.99 (16-site pyrochlore in the spin-ice regime),
a chi^2 of their z values as if independent false-fails a correct 12-point set several times more often than its
nominal 1%; the Hotelling tests stay at their nominal rate. Seeds are fixed, so the tests are deterministic."""
import numpy as np
from scipy.stats import chi2, ttest_1samp, ttest_ind

from qmc_suite.analysis import combine_p, hotelling_two_sample, hotelling_vs_ref, t_to_normal

# correlation of (E, C, Gs, Gc) between seeds at low-T points of the 16-site pyrochlore (rounded)
CORR = np.array([[1.0, 0.3, -0.9, -0.95], [0.3, 1.0, -0.2, -0.25], [-0.9, -0.2, 1.0, 0.95], [-0.95, -0.25, 0.95, 1.0]])


def test_univariate_limits():
    """One observable: the one-sample test is Student's t, the two-sample one Welch's t, and combine_p of k = 1 points
    is the chi^2 of the normal-equivalent z values."""
    rng = np.random.default_rng(11)
    a, b = rng.normal(0.2, 1.0, 16), rng.normal(0.0, 3.0, 8)
    assert abs(hotelling_vs_ref(a, [0.0])["p"] - ttest_1samp(a, 0.0).pvalue) < 1e-12
    assert abs(hotelling_two_sample(a, b)["p"] - ttest_ind(a, b, equal_var=False).pvalue) < 1e-12
    ts = [hotelling_vs_ref(rng.normal(0, 1, 16), [0.0]) for _ in range(5)]
    zn = np.array([t["z_normal"][0] for t in ts])
    assert abs(combine_p([t["p"] for t in ts], 1) - chi2.sf(np.sum(zn ** 2), 5)) < 1e-10
    assert abs(t_to_normal(2.0, 1e6) - 2.0) < 1e-5


def test_correlated_observables_calibration():
    """Null hypothesis true (means = reference), 12 points x 4 correlated observables x 16 seeds: the v2 rule
    (Hotelling per point, combined) fails ~1% of sets; v1 (independent-z chi^2) fails > 2.5%."""
    rng = np.random.default_rng(12)
    sd = np.array([1.0, 50.0, 2.0, 3.0])
    cov = CORR * np.outer(sd, sd)
    n_sets, v1_fail, v2_fail = 1500, 0, 0
    for _ in range(n_sets):
        pts = [hotelling_vs_ref(rng.multivariate_normal(np.zeros(4), cov, 16), np.zeros(4)) for _ in range(12)]
        zn = np.concatenate([t["z_normal"] for t in pts])
        v1_fail += chi2.sf(np.sum(zn ** 2), zn.size) < 0.01
        v2_fail += combine_p([t["p"] for t in pts], 4) < 0.01
    assert v2_fail / n_sets < 0.022, v2_fail                       # nominal 0.01; binomial 3 sigma ~0.018
    assert v1_fail / n_sets > 0.025, v1_fail                       # the v1 flaw (4-5% here)


def test_two_sample_calibration_and_power():
    """Two-sample (SSE vs worm, 8 seeds each, unequal covariances): ~nominal false-fail rate under the null, and a
    shift of 3 standard errors along one observable is found most of the time."""
    rng = np.random.default_rng(13)
    c1 = CORR * np.outer([1, 10, 2, 2], [1, 10, 2, 2])
    c2 = CORR * np.outer([1.5, 3, 1, 1], [1.5, 3, 1, 1])
    ps = np.array([hotelling_two_sample(rng.multivariate_normal(np.zeros(4), c1, 8),
                                        rng.multivariate_normal(np.zeros(4), c2, 8))["p"] for _ in range(3000)])
    assert 0.03 < np.mean(ps < 0.05) < 0.07, np.mean(ps < 0.05)
    shift = np.array([3 * np.hypot(1, 1.5) / np.sqrt(8), 0, 0, 0])
    ps = np.array([hotelling_two_sample(rng.multivariate_normal(shift, c1, 8),
                                        rng.multivariate_normal(np.zeros(4), c2, 8))["p"] for _ in range(500)])
    assert np.mean(ps < 0.05) > 0.5


def test_block_jackknife():
    """analysis.block_jackknife (= C++ qmc/jackknife.hpp, which the program tests compare against): the value uses every
    bin; for a linear f the pseudo-values are the block means, so the error is the standard error of the block means
    for equal blocks and (1/B) sum_j (mean_j - mean)^2 m_j / (nb - m_j) for unequal ones; fewer bins than max_blocks
    is the delete-one-bin jackknife."""
    from qmc_suite.analysis import block_jackknife
    rng = np.random.default_rng(5)
    x = rng.normal(1.0, 0.3, (40, 2))
    v, e = block_jackknife(x, lambda m: m[0])
    assert abs(v - x[:, 0].mean()) < 1e-14
    m = np.array([2] * 8 + [1] * 24)                        # 40 bins in 32 blocks: the first 40 % 32 = 8 hold two
    edges = np.concatenate([[0], np.cumsum(m)])
    bm = np.array([x[edges[j]:edges[j + 1], 0].mean() for j in range(32)])
    assert abs(e - np.sqrt(np.sum((bm - v) ** 2 * m / (40 - m)) / 32)) < 1e-14
    y = x[:32]
    _, e = block_jackknife(y, lambda m: m[0])
    assert abs(e - y[:, 0].std(ddof=1) / np.sqrt(32)) < 1e-14
    z = rng.normal(1.0, 0.3, (64, 2))                       # equal blocks of two
    _, e = block_jackknife(z, lambda m: m[0])
    assert abs(e - z[:, 0].reshape(32, 2).mean(1).std(ddof=1) / np.sqrt(32)) < 1e-14
    f = lambda m: m[0] / m[1]                              # nonlinear: equal blocks = textbook delete-one-block form
    v, e = block_jackknife(z, f)
    blk = z.reshape(32, 2, 2).sum(1)
    loo = np.array([f((z.sum(0) - blk[j]) / 62) for j in range(32)])
    assert abs(v - f(z.mean(0))) < 1e-14 and abs(e - np.sqrt(31 / 32 * np.sum((loo - loo.mean()) ** 2))) < 1e-12
    assert np.isnan(block_jackknife(x[:1], lambda m: m[0])[1]) and np.isnan(block_jackknife(x[:0], lambda m: m[0])[0])
