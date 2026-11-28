from math import comb

import numpy as np
import pytest

from hu.invariants import (LINEAR_INVARIANT_DEGREES, LINEAR_INVARIANT_WEIGHTS,
                           absolute_orthogonal_invariants,
                           complex_invariant, invariants_from_complex, linear_absolute_invariants,
                           linear_invariants, principal_axis_angle, principal_axis_moments)
from hu.moments import central_moments, normalized_moments
from hu.transforms import apply_linear, reflection, rotation, similitude

from .conftest import assert_close, make_pattern

ORDER = 5
PAIRS = [(p, n - p) for n in range(2, ORDER + 1) for p in range(n + 1)]


def mu_of(pattern, order=ORDER):
    return central_moments(*pattern, order)


def eta_of(pattern):
    return normalized_moments(central_moments(*pattern, 3))


# ---- Eq. 40 ---------------------------------------------------------------

@pytest.mark.parametrize("p", [2, 3, 4, 5])
def test_eq40_first_line(p, pattern):
    mu = mu_of(pattern)
    expected = sum(comb(p, k) * (-1j)**k * mu[(p - k, k)] for k in range(p + 1))
    assert_close(complex_invariant(mu, p, 0), expected)


@pytest.mark.parametrize("p", [2, 4])
def test_eq40_symmetric_middle_term(p, pattern):
    mu = mu_of(pattern)
    expected = sum(comb(p // 2, k) * mu[(p - 2 * k, 2 * k)] for k in range(p // 2 + 1))
    assert_close(complex_invariant(mu, p // 2, p // 2), expected)


def test_explicit_low_order_forms(pattern):
    # Eq. 58 and Eq. 60 write I20, I30, I21 out in the mu's.
    mu = mu_of(pattern)
    assert_close(complex_invariant(mu, 2, 0), (mu[(2, 0)] - mu[(0, 2)]) - 2j * mu[(1, 1)])
    assert_close(complex_invariant(mu, 3, 0),
                 (mu[(3, 0)] - 3 * mu[(1, 2)]) - 1j * (3 * mu[(2, 1)] - mu[(0, 3)]))
    assert_close(complex_invariant(mu, 2, 1),
                 (mu[(3, 0)] + mu[(1, 2)]) - 1j * (mu[(2, 1)] + mu[(0, 3)]))


# ---- Eqs. 39 and 43: behaviour under orthogonal maps -------------------------------

@pytest.mark.parametrize("theta", [0.3, 1.9, -2.6])
def test_eq39_rotation_phases(theta, pattern):
    mu = mu_of(pattern)
    mu_r = mu_of(apply_linear(*pattern, rotation(theta)))
    for p, q in PAIRS:
        assert_close(complex_invariant(mu_r, p, q),
                     np.exp(1j * (p - q) * theta) * complex_invariant(mu, p, q))


@pytest.mark.parametrize("theta", [0.3, 1.9, -2.6])
def test_eq43_reflection_phases(theta, pattern):
    mu = mu_of(pattern)
    mu_r = mu_of(apply_linear(*pattern, reflection(theta)))
    for p, q in PAIRS:
        assert_close(complex_invariant(mu_r, p, q),
                     np.exp(1j * (q - p) * theta) * complex_invariant(mu, q, p))


def test_eq60_third_order_moments_after_rotation(pattern):
    theta = 0.77
    mu = mu_of(pattern)
    mu_r = mu_of(apply_linear(*pattern, rotation(theta)))
    lhs1 = (mu_r[(3, 0)] - 3 * mu_r[(1, 2)]) - 1j * (3 * mu_r[(2, 1)] - mu_r[(0, 3)])
    rhs1 = np.exp(3j * theta) * ((mu[(3, 0)] - 3 * mu[(1, 2)]) - 1j * (3 * mu[(2, 1)] - mu[(0, 3)]))
    lhs2 = (mu_r[(3, 0)] + mu_r[(1, 2)]) - 1j * (mu_r[(2, 1)] + mu_r[(0, 3)])
    rhs2 = np.exp(1j * theta) * ((mu[(3, 0)] + mu[(1, 2)]) - 1j * (mu[(2, 1)] + mu[(0, 3)]))
    assert_close(lhs1, rhs1)
    assert_close(lhs2, rhs2)


# ---- Eqs. 44-47, 61, 62: the absolute invariants -----------------------------------

def test_eq61_literal_formulas_equal_complex_forms(pattern):
    mu = mu_of(pattern)
    phi, skew62 = absolute_orthogonal_invariants(mu)
    vals, skew46 = invariants_from_complex(mu)
    assert_close(vals.imag, np.zeros(6))
    vals = vals.real
    assert_close(phi[0], vals[0])            # I11
    assert_close(phi[1], vals[1])            # I20 I02
    assert_close(phi[2], vals[2])            # I30 I03
    assert_close(phi[3], vals[3])            # I21 I12
    assert_close(2 * phi[4], vals[4])        # Eq. 45 (third) is twice the printed Eq. 61 term
    assert_close(2 * phi[5], vals[5])        # Eq. 47 is twice the printed Eq. 61 term
    assert_close(skew62, -skew46.real / 2)   # Eq. 62 vs Eq. 46: constant factor -1/2


def test_eq61_invariant_under_translation_scale_rotation(pattern):
    base = absolute_orthogonal_invariants(eta_of(pattern))
    M = similitude(3.1) @ rotation(1.234)
    moved = apply_linear(*pattern, M, t=(5.0, -2.0))
    out = absolute_orthogonal_invariants(eta_of(moved))
    assert_close(out[0], base[0])
    assert_close(out[1], base[1])


def test_eq62_skew_invariant_flips_sign_under_reflection(pattern):
    phi, skew = absolute_orthogonal_invariants(eta_of(pattern))
    refl = apply_linear(*pattern, reflection(0.6) @ similitude(1.7), t=(1.0, 2.0))
    phi_r, skew_r = absolute_orthogonal_invariants(eta_of(refl))
    assert_close(phi_r, phi)
    assert_close(skew_r, -skew)
    assert abs(skew) > 1e-6 * np.max(np.abs(phi[2:4]))**2.5  # not trivially zero


def test_half_turn_keeps_all_seven_including_skew(pattern):
    # "6" and "9" cannot be told apart by these invariants (Section IV-A).
    phi, skew = absolute_orthogonal_invariants(eta_of(pattern))
    phi_r, skew_r = absolute_orthogonal_invariants(eta_of(apply_linear(*pattern, rotation(np.pi))))
    assert_close(phi_r, phi)
    assert_close(skew_r, skew)


def test_six_invariants_are_independent_and_skew_adds_none():
    # Section III-D: second and third order give 2 + 4 - 1 = 5 plus the angle-free
    # combination, i.e. six independent absolute invariants; the skew one is dependent.
    keys = [(2, 0), (1, 1), (0, 2), (3, 0), (2, 1), (1, 2), (0, 3)]
    mu0 = mu_of(make_pattern(5))
    base = np.array([mu0[k] for k in keys])

    def feats(vec, with_skew):
        mu = dict(zip(keys, vec))
        phi, skew = absolute_orthogonal_invariants(mu)
        return np.append(phi, skew) if with_skew else phi

    def log_jacobian(with_skew):
        f0 = feats(base, with_skew)
        J = np.zeros((len(f0), len(base)))
        for j in range(len(base)):
            h = 1e-6 * abs(base[j])
            up, dn = base.copy(), base.copy()
            up[j] += h
            dn[j] -= h
            J[:, j] = (feats(up, with_skew) - feats(dn, with_skew)) / (2 * h)
        return J * np.abs(base)[None, :] / np.abs(f0)[:, None]

    sv6 = np.linalg.svd(log_jacobian(False), compute_uv=False)
    sv7 = np.linalg.svd(log_jacobian(True), compute_uv=False)
    assert sv6[5] > 1e-3 * sv6[0]          # six independent directions
    assert np.sum(sv7 > 1e-6 * sv7[0]) == 6  # skew invariant adds no new direction


# ---- principal axes (Eqs. 58, 59) -------------------------------------------------

def test_principal_axes_diagonalize_second_moments(pattern):
    theta = principal_axis_angle(*pattern)
    mu = central_moments(*apply_linear(*pattern, rotation(theta)), 3)
    assert abs(mu[(1, 1)]) < 1e-10 * (mu[(2, 0)] + mu[(0, 2)])
    assert mu[(2, 0)] > mu[(0, 2)]
    assert mu[(3, 0)] > 0


def test_principal_axis_moments_are_pose_independent(pattern):
    ref = normalized_moments(principal_axis_moments(*pattern))
    for seed_theta, alpha, t in [(0.4, 1.0, (0, 0)), (2.2, 0.35, (4, -1)), (-1.1, 5.0, (-7, 3))]:
        moved = apply_linear(*pattern, similitude(alpha) @ rotation(seed_theta), t=t)
        out = normalized_moments(principal_axis_moments(*moved))
        assert_close([out[k] for k in ref], [ref[k] for k in ref])


# ---- general linear maps (Eqs. 54-57) ----------------------------------------------

LINEAR_MAPS = [np.array([[1.3, -0.4], [0.8, 2.1]]),
               np.array([[0.7, 1.1], [1.6, -0.3]])]  # second has det < 0


@pytest.mark.parametrize("M", LINEAR_MAPS)
def test_linear_invariants_transform_with_degree_and_weight(M, pattern):
    # Each moment gains |J| (Eq. 23), so a degree-k invariant of weight w gains
    # |J|^k det^w.  Eq. 26 prints only |J| det^w, which holds for k = 1 only.
    mu = mu_of(pattern, 3)
    mu_t = mu_of(apply_linear(*pattern, M), 3)
    det = np.linalg.det(M)
    factor = (abs(det)**np.array(LINEAR_INVARIANT_DEGREES)
              * det**np.array(LINEAR_INVARIANT_WEIGHTS))
    assert_close(linear_invariants(mu_t), factor * linear_invariants(mu))


@pytest.mark.parametrize("M", LINEAR_MAPS)
def test_eq26_as_printed_fails_for_invariants_above_degree_one(M, pattern):
    mu = mu_of(pattern, 3)
    mu_t = mu_of(apply_linear(*pattern, M), 3)
    det = np.linalg.det(M)
    printed = abs(det) * det**np.array(LINEAR_INVARIANT_WEIGHTS) * linear_invariants(mu)
    ratio = linear_invariants(mu_t) / printed
    assert_close(ratio, abs(det)**(np.array(LINEAR_INVARIANT_DEGREES) - 1))
    assert not np.allclose(ratio, 1.0)


@pytest.mark.parametrize("M", LINEAR_MAPS)
def test_eq56_with_corrected_exponents_is_invariant(M, pattern):
    mu = mu_of(pattern, 3)
    mu_t = mu_of(apply_linear(*pattern, M, t=(2.0, 1.0)), 3)
    assert_close(linear_absolute_invariants(mu_t), linear_absolute_invariants(mu))


def test_eq56_exponents_as_printed_are_not_invariant(pattern):
    M = LINEAR_MAPS[0]
    mu = mu_of(pattern, 3)
    mu_t = mu_of(apply_linear(*pattern, M), 3)
    ratio = (linear_absolute_invariants(mu_t, as_printed=True)
             / linear_absolute_invariants(mu, as_printed=True))
    assert not np.allclose(ratio, 1.0, rtol=1e-3)


# ---- n-fold symmetry theorem (Section IV-B) ---------------------------------------

def symmetric_pattern(n, seed=7):
    x, y, w = make_pattern(seed, n=25)
    x, y = x - np.average(x, weights=w), y - np.average(y, weights=w)
    xs, ys, ws = [], [], []
    for k in range(n):
        xr, yr, wr = apply_linear(x, y, w, rotation(2 * np.pi * k / n))
        xs.append(xr), ys.append(yr), ws.append(wr)
    return np.concatenate(xs), np.concatenate(ys), np.concatenate(ws)


@pytest.mark.parametrize("n", [3, 4, 5])
def test_nfold_symmetry_kills_invariants_with_non_multiple_phase(n):
    mu = mu_of(symmetric_pattern(n), ORDER)
    scale = {k: abs(complex_invariant(mu, *k)) for k in [(1, 1), (2, 2)]}
    for p, q in PAIRS:
        w_ = abs(p - q)
        magnitude = abs(complex_invariant(mu, p, q))
        reference = mu[(0, 0)] * 10.0**(p + q)
        if w_ % n:
            assert magnitude < 1e-9 * reference, (n, p, q, magnitude)
    # allowed ones are not accidentally zero
    assert abs(complex_invariant(mu, 1, 1)) > 1e-3
    if n == 3:
        assert abs(complex_invariant(mu, 3, 0)) > 1e-6
        assert abs(complex_invariant(mu, 2, 0)) < 1e-9
    if n == 4:
        assert abs(complex_invariant(mu, 4, 0)) > 1e-6


def test_principal_axes_undefined_for_three_fold_symmetry():
    assert principal_axis_angle(*symmetric_pattern(3)) is None
