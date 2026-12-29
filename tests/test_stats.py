import math

import numpy as np
import pytest

from itemlint import stats


@pytest.fixture
def x():
    rng = np.random.default_rng(0)
    ability = rng.normal(size=(30, 1))
    return (rng.random((30, 40)) < 1 / (1 + np.exp(-1.5 * (ability - rng.normal(size=40))))).astype(float)


def test_alpha_by_hand():
    # item variances 1/3, 1/3, 1/3; total variance 7/3
    x = np.array([[1, 1, 0], [1, 1, 1], [0, 0, 0]], float)
    assert stats.cronbach_alpha(x) == pytest.approx(1.5 * (1 - 1 / (7 / 3)))


def test_alpha_matches_kr20(x):
    n, k = x.shape
    p = x.mean(axis=0)
    kr20 = k / (k - 1) * (1 - (p * (1 - p)).sum() / x.sum(axis=1).var())
    assert stats.cronbach_alpha(x) == pytest.approx(kr20)


def test_alpha_undefined():
    assert math.isnan(stats.cronbach_alpha(np.ones((5, 5))))
    assert math.isnan(stats.cronbach_alpha(np.ones((5, 1))))


def test_alpha_ci_brackets_estimate(x):
    lo, hi = stats.alpha_ci(x, n_boot=500)
    assert lo < stats.cronbach_alpha(x) < hi
    assert (lo, hi) == stats.alpha_ci(x, n_boot=500)
    assert math.isnan(stats.alpha_ci(np.ones((5, 5)), n_boot=50)[0])


def test_spearman_brown():
    assert stats.spearman_brown(0.5, 2) == pytest.approx(2 / 3)
    assert stats.items_needed(0.5, 100, 0.8) == 400
    n = stats.items_needed(0.73, 57, 0.9)
    assert stats.spearman_brown(0.73, n / 57) >= 0.9 > stats.spearman_brown(0.73, (n - 1) / 57)
    for bad in [(0, 10, 0.9), (0.5, 10, 1), (0.5, 0, 0.9)]:
        with pytest.raises(ValueError):
            stats.items_needed(*bad)


def test_bh_by_hand():
    got = stats.bh_adjust([0.01, 0.04, np.nan, 0.03, 0.5])
    assert np.isnan(got[2])
    assert got[[0, 1, 3, 4]] == pytest.approx([0.04, 0.04 * 4 / 3, 0.04 * 4 / 3, 0.5])


def test_bh_matches_statsmodels():
    mt = pytest.importorskip("statsmodels.stats.multitest")
    p = np.random.default_rng(1).random(200) ** 3
    assert stats.bh_adjust(p) == pytest.approx(mt.multipletests(p, method="fdr_bh")[1])


def test_t_cdf_matches_scipy():
    ss = pytest.importorskip("scipy.stats")
    for df in (1, 3, 8, 22, 150):
        for t in (-12, -3.1, -1, -0.2, 0, 0.7, 2.5, 9):
            assert stats.t_cdf(t, df) == pytest.approx(ss.t.cdf(t, df), rel=1e-8, abs=1e-12)


def test_item_rest_matches_scipy(x):
    ss = pytest.importorskip("scipy.stats")
    r = stats.item_rest(x)
    for j in range(x.shape[1]):
        rest = np.delete(x, j, axis=1).sum(axis=1)
        ref = ss.pearsonr(x[:, j], rest, alternative="less")
        assert r[j] == pytest.approx(ref.statistic)
        assert stats.corr_pvalue_less(r[j], len(x)) == pytest.approx(ref.pvalue, abs=1e-9)


def test_item_rest_constant():
    x = np.array([[1, 0, 1], [1, 1, 1], [1, 0, 0]], float)
    assert np.isnan(stats.item_rest(x)[0])


def test_group_means():
    x = np.array([[0, 0, 1], [0, 1, 0], [1, 1, 0]], float)
    top, bottom = stats.group_means(x)
    assert top[2] == 0 and bottom[2] == 1


def test_spearman_matches_scipy():
    ss = pytest.importorskip("scipy.stats")
    rng = np.random.default_rng(2)
    a, b = rng.integers(0, 6, 40), rng.integers(0, 6, 40)
    assert stats.rankdata(a) == pytest.approx(ss.rankdata(a))
    assert stats.spearman(a, b) == pytest.approx(ss.spearmanr(a, b).statistic)
