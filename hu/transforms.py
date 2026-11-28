"""Coordinate transformations acting on a weighted point set.

The paper moves the density with the points: rho'(x', y') = rho(x, y), while the
area element becomes |J| dx dy (Eq. 21).  For a weighted point set that means
the weights are multiplied by |det M| under a linear map.
"""
import numpy as np


def rotation(theta):
    """Proper rotation of Eq. 32."""
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[c, s], [-s, c]])


def reflection(theta):
    """Improper orthogonal map of Eq. 41 (rotation followed by a reflection)."""
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[c, s], [s, -c]])


def similitude(alpha):
    """Change of size, Eq. 27."""
    return alpha * np.eye(2)


def apply_linear(x, y, w, M, t=(0.0, 0.0)):
    """(x', y') = M (x, y) + t (Eqs. 10 and 17); weights scale by |det M|."""
    M = np.asarray(M, dtype=float)
    xy = M @ np.vstack([x, y])
    return xy[0] + t[0], xy[1] + t[1], w * abs(np.linalg.det(M))
