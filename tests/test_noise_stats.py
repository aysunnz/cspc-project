import numpy as np
from scipy import stats
from src.noise_stats import correlation_by_lag


def test_shapiro_accepts_normal_data():
    rng = np.random.default_rng(42)
    assert stats.shapiro(rng.normal(size=3000)).pvalue > 0.05


def test_shapiro_rejects_uniform_data():
    rng = np.random.default_rng(42)
    assert stats.shapiro(rng.uniform(size=3000)).pvalue < 0.05


def test_finds_known_shift():
    a = np.random.default_rng(42).normal(size=1000)
    b = np.roll(a, 10)
    lags, r = correlation_by_lag(a, b, 100, 900, 30)
    assert lags[np.argmax(np.abs(r))] == 10


def test_self_correlation_is_one():
    a = np.random.default_rng(42).normal(size=1000)
    lags, r = correlation_by_lag(a, a, 100, 900, 0)
    assert np.isclose(r[0], 1.0)