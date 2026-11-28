import numpy as np
import pytest


def make_pattern(seed=0, n=60):
    """Asymmetric weighted point cloud: all moments up to order 5 are generic."""
    rng = np.random.default_rng(seed)
    x = rng.gamma(2.0, 2.0, n) + 0.3 * rng.normal(size=n)
    y = rng.gamma(3.0, 1.5, n) - 0.5 * x + 0.3 * rng.normal(size=n)
    w = rng.uniform(0.2, 1.0, n)
    return x, y, w / w.sum()


@pytest.fixture
def pattern():
    return make_pattern(seed=1)


def assert_close(actual, expected, rtol=1e-8):
    """Relative comparison scaled by the largest magnitude involved."""
    actual, expected = np.asarray(actual), np.asarray(expected)
    scale = max(np.max(np.abs(expected)), np.max(np.abs(actual)), 1e-300)
    np.testing.assert_allclose(actual, expected, rtol=rtol, atol=rtol * scale)
