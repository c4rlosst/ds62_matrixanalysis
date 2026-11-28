"""Moment invariants from Hu (1962), Section III.

Moment dictionaries are keyed (p, q) -> mu_pq and must be central moments.
"""
from math import comb

import numpy as np

from .moments import central_moments
from .transforms import apply_linear, rotation


def complex_invariant(mu, p, q):
    """I_pq of Eq. 40: the coefficient that picks up the phase exp(i(p-q)theta).

    For p >= q it equals sum mu_ab * [coefficient of x^a y^b in
    (x - iy)^(p-q) (x^2 + y^2)^q]; for p < q it is the complex conjugate of I_qp.
    """
    if p < q:
        return np.conj(complex_invariant(mu, q, p))
    m, r, n = p - q, q, p + q
    lin = np.array([comb(m, k) * (-1j)**k for k in range(m + 1)], dtype=complex)
    quad = np.zeros(2 * r + 1, dtype=complex)
    quad[::2] = [comb(r, s) for s in range(r + 1)]
    coef = np.convolve(lin, quad)
    return sum(coef[k] * mu[(n - k, k)] for k in range(n + 1))


def absolute_orthogonal_invariants(mu):
    """The six absolute invariants of Eq. 61 and the skew invariant of Eq. 62,
    evaluated literally from the printed polynomials in the central moments."""
    m20, m02, m11 = mu[(2, 0)], mu[(0, 2)], mu[(1, 1)]
    m30, m21, m12, m03 = mu[(3, 0)], mu[(2, 1)], mu[(1, 2)], mu[(0, 3)]
    a, b = m30 - 3 * m12, 3 * m21 - m03
    c, d = m30 + m12, m21 + m03
    phi = np.array([
        m20 + m02,
        (m20 - m02)**2 + 4 * m11**2,
        a**2 + b**2,
        c**2 + d**2,
        a * c * (c**2 - 3 * d**2) + b * d * (3 * c**2 - d**2),
        (m20 - m02) * (c**2 - d**2) + 4 * m11 * c * d,
    ])
    skew = b * c * (c**2 - 3 * d**2) - a * d * (3 * c**2 - d**2)
    return phi, skew


def invariants_from_complex(mu):
    """Eqs. 44-47 written with the I_pq of Eq. 40.

    Returns (I11, I20 I02, I30 I03, I21 I12, I30 I12^3 + I03 I21^3,
    I20 I12^2 + I02 I21^2) and the skew form (1/i)(I30 I12^3 - I03 I21^3).
    """
    I = lambda p, q: complex_invariant(mu, p, q)
    I11, I20, I02 = I(1, 1), I(2, 0), I(0, 2)
    I30, I21, I12, I03 = I(3, 0), I(2, 1), I(1, 2), I(0, 3)
    vals = np.array([
        I11,
        I20 * I02,
        I30 * I03,
        I21 * I12,
        I30 * I12**3 + I03 * I21**3,
        I20 * I12**2 + I02 * I21**2,
    ])
    skew = (I30 * I12**3 - I03 * I21**3) / 1j
    return vals, skew


def principal_axis_angle(x, y, w):
    """Rotation angle of the principal axes (Eq. 59 plus the paper's sign rules).

    Eq. 59 gives tan(2 theta) = 2 mu11 / (mu20 - mu02); this leaves four angles
    theta0 + k pi/2.  Requiring mu'20 > mu'02 and mu'30 > 0 (Section IV-B)
    leaves one.  Undefined (returns None) for patterns whose second moments are
    isotropic, e.g. n-fold symmetric patterns with n >= 3, and ambiguous when
    mu'30 is zero.
    """
    mu = central_moments(x, y, w, 2)
    num, den = 2 * mu[(1, 1)], mu[(2, 0)] - mu[(0, 2)]
    scale = mu[(2, 0)] + mu[(0, 2)]
    if np.hypot(num, den) < 1e-9 * abs(scale):
        return None
    theta0 = 0.5 * np.arctan2(num, den)
    best = None
    for k in range(4):
        theta = theta0 + k * np.pi / 2
        xr, yr, wr = apply_linear(x, y, w, rotation(theta))
        m = central_moments(xr, yr, wr, 3)
        if m[(2, 0)] > m[(0, 2)] and m[(3, 0)] > 0:
            best = theta
    if best is None:
        return None
    return float(np.arctan2(np.sin(best), np.cos(best)))


def principal_axis_moments(x, y, w, order=3):
    """Central moments in the frame of the principal axes (Section IV-B)."""
    theta = principal_axis_angle(x, y, w)
    if theta is None:
        raise ValueError("principal axes are not defined for this pattern")
    xr, yr, wr = apply_linear(x, y, w, rotation(theta))
    return central_moments(xr, yr, wr, order)


def linear_invariants(mu):
    """I1..I4 of Eq. 54 for the forms (A,B,C)(u,v)^2 and (a,b,c,d)(u,v)^3."""
    A, B, C = mu[(2, 0)], mu[(1, 1)], mu[(0, 2)]
    a, b, c, d = mu[(3, 0)], mu[(2, 1)], mu[(1, 2)], mu[(0, 3)]
    I1 = A * C - B**2
    I2 = (a * d - b * c)**2 - 4 * (a * c - b**2) * (b * d - c**2)
    I3 = A * (b * d - c**2) - B * (a * d - b * c) + C * (a * c - b**2)
    I4 = (a**2 * C**3 - 6 * a * b * B * C**2 + 6 * a * c * C * (2 * B**2 - A * C)
          + a * d * (6 * A * B * C - 8 * B**3)
          + 9 * b**2 * A * C**2 - 18 * b * c * A * B * C
          + 6 * b * d * A * (2 * B**2 - A * C)
          + 9 * c**2 * A**2 * C - 6 * c * d * B * A**2 + d**2 * A**3)
    return np.array([I1, I2, I3, I4])


LINEAR_INVARIANT_WEIGHTS = (2, 6, 4, 6)
# Degree of each invariant in the moments (counted from the printed polynomials).
LINEAR_INVARIANT_DEGREES = (2, 4, 3, 5)
# Exponents of mu_00 printed in Eq. 56 (from Eq. 26: I(mu') = |J| Delta^w I(mu)).
PAPER_NORMALIZER_POWERS = (3, 7, 5, 7)
# Exponents that actually make I/mu_00^e invariant: each coefficient carries one
# factor |J| (Eq. 23), so a degree-k invariant picks up |J|^k |Delta|^w.
CORRECTED_NORMALIZER_POWERS = tuple(k + w for k, w in
                                    zip(LINEAR_INVARIANT_DEGREES, LINEAR_INVARIANT_WEIGHTS))


def linear_absolute_invariants(mu, as_printed=False):
    """I_k / mu_00^e (Eq. 56).  as_printed=True uses the paper's exponents
    (3, 7, 5, 7); the default uses the corrected ones (4, 10, 7, 11)."""
    powers = PAPER_NORMALIZER_POWERS if as_printed else CORRECTED_NORMALIZER_POWERS
    return linear_invariants(mu) / mu[(0, 0)]**np.array(powers)
