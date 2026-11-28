import numpy as np

from hu.data import FIG2_M, FIG2_W
from hu.moments import (central_from_raw, central_moments, grid_to_points,
                        normalized_moments, raw_moments)
from hu.transforms import apply_linear, rotation, similitude

from .conftest import assert_close, make_pattern


def test_central_moments_ignore_translation():
    # Eq. 10 and the Theorem below it.
    x, y, w = make_pattern(2)
    xt, yt, wt = apply_linear(x, y, w, np.eye(2), t=(3.7, -12.0))
    a, b = central_moments(x, y, w, 5), central_moments(xt, yt, wt, 5)
    assert_close([b[k] for k in a], [a[k] for k in a])


def test_first_order_central_moments_vanish(pattern):
    mu = central_moments(*pattern, 3)
    assert abs(mu[(1, 0)]) < 1e-12 and abs(mu[(0, 1)]) < 1e-12


def test_eq11_matches_direct_central_moments(pattern):
    mu = central_moments(*pattern, 3)
    from_raw = central_from_raw(raw_moments(*pattern, 3))
    assert_close([from_raw[k] for k in from_raw], [mu[k] for k in from_raw])


def test_similitude_scaling_law_and_normalization(pattern):
    # Eq. 29: mu'_pq = alpha^(p+q+2) mu_pq; Eq. 31: normalized moments unchanged.
    alpha = 2.7
    mu = central_moments(*pattern, 4)
    mu_s = central_moments(*apply_linear(*pattern, similitude(alpha)), 4)
    assert_close([mu_s[k] for k in mu], [alpha**(k[0] + k[1] + 2) * mu[k] for k in mu])
    eta, eta_s = normalized_moments(mu), normalized_moments(mu_s)
    assert_close([eta_s[k] for k in eta], [eta[k] for k in eta])


def test_zeroth_moment_scales_with_jacobian(pattern):
    # Eq. 55 for a general linear map.
    M = np.array([[1.3, -0.4], [0.8, 2.1]])
    mu = central_moments(*pattern, 0)
    mu_t = central_moments(*apply_linear(*pattern, M), 0)
    assert_close(mu_t[(0, 0)], abs(np.linalg.det(M)) * mu[(0, 0)])


def test_characteristic_function_series():
    # Eq. 4: phi(u, v) = sum m_pq (iu)^p (iv)^q / (p! q!)
    from math import factorial
    x, y, w = make_pattern(3, n=30)
    x, y = x / 10, y / 10
    u, v = 0.7, -0.4
    direct = np.sum(w * np.exp(1j * (u * x + v * y)))
    m = raw_moments(x, y, w, 24)
    series = sum(m[(p, q)] * (1j * u)**p * (1j * v)**q / (factorial(p) * factorial(q))
                 for (p, q) in m)
    assert abs(direct - series) < 1e-10


def test_grid_rotated_by_quarter_turn_has_same_moments():
    img = FIG2_W
    mu = central_moments(*grid_to_points(img), 3)
    mu_r = central_moments(*grid_to_points(np.rot90(img)), 3)
    assert_close(mu_r[(2, 0)] + mu_r[(0, 2)], mu[(2, 0)] + mu[(0, 2)])
    assert_close(np.hypot(mu_r[(2, 0)] - mu_r[(0, 2)], 2 * mu_r[(1, 1)]),
                 np.hypot(mu[(2, 0)] - mu[(0, 2)], 2 * mu[(1, 1)]))


def test_rotation_is_proper():
    assert abs(np.linalg.det(rotation(0.9)) - 1.0) < 1e-14
