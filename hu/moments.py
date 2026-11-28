"""Two-dimensional moments as defined in Hu (1962), Section II.

A pattern is handled as a weighted point set (x, y, w): w is the density
rho(x, y) times the area of the cell around (x, y).  Every moment is then a
finite sum, so the identities of the paper hold exactly (up to float error).
"""
import numpy as np


def grid_to_points(img):
    """Cell coordinates and weights of a gray-level grid (x = column, y = row)."""
    img = np.asarray(img, dtype=float)
    ys, xs = np.mgrid[0:img.shape[0], 0:img.shape[1]]
    return xs.ravel().astype(float), ys.ravel().astype(float), img.ravel()


def _orders(order):
    return [(p, k - p) for k in range(order + 1) for p in range(k + 1)]


def raw_moments(x, y, w, order):
    """m_pq = sum w x^p y^q for p + q <= order (Eq. 1)."""
    return {(p, q): float(np.sum(w * x**p * y**q)) for p, q in _orders(order)}


def central_moments(x, y, w, order):
    """mu_pq about the centroid (Eqs. 8, 9, 12)."""
    m00 = np.sum(w)
    xb = np.sum(w * x) / m00
    yb = np.sum(w * y) / m00
    return {(p, q): float(np.sum(w * (x - xb)**p * (y - yb)**q))
            for p, q in _orders(order)}


def central_from_raw(m):
    """Central moments up to order 3 from raw moments, written out as in Eq. 11."""
    mu0 = m[(0, 0)]
    xb, yb = m[(1, 0)] / mu0, m[(0, 1)] / mu0
    return {
        (0, 0): mu0,
        (1, 0): 0.0,
        (0, 1): 0.0,
        (2, 0): m[(2, 0)] - mu0 * xb**2,
        (1, 1): m[(1, 1)] - mu0 * xb * yb,
        (0, 2): m[(0, 2)] - mu0 * yb**2,
        (3, 0): m[(3, 0)] - 3 * m[(2, 0)] * xb + 2 * mu0 * xb**3,
        (2, 1): m[(2, 1)] - m[(2, 0)] * yb - 2 * m[(1, 1)] * xb + 2 * mu0 * xb**2 * yb,
        (1, 2): m[(1, 2)] - m[(0, 2)] * xb - 2 * m[(1, 1)] * yb + 2 * mu0 * xb * yb**2,
        (0, 3): m[(0, 3)] - 3 * m[(0, 2)] * yb + 2 * mu0 * yb**3,
    }


def normalized_moments(mu):
    """mu_pq / mu_00^((p+q)/2 + 1) for p + q >= 2 (Eq. 31)."""
    mu00 = mu[(0, 0)]
    return {(p, q): v / mu00**((p + q) / 2 + 1)
            for (p, q), v in mu.items() if p + q >= 2}
