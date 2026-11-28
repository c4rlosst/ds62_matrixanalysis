"""Feature vectors computed from a gray-level grid."""
import numpy as np

from .invariants import absolute_orthogonal_invariants, principal_axis_moments
from .moments import central_moments, grid_to_points, normalized_moments

FEATURE_KINDS = ("xy", "hu4", "hu6", "hu7", "pa6")


def extract(grid, kind, c=1.0):
    """Feature vector of one pattern.

    xy   : (X, Y) of Eq. 63 on Eq. 31 moments, times c (the paper's two features)
    hu4  : first four absolute orthogonal invariants of Eq. 61
    hu6  : all six absolute invariants of Eq. 61 (the paper's suggested P = 6)
    hu7  : hu6 plus the skew invariant of Eq. 62
    pa6  : normalized moments in the principal-axes frame (Section IV-B):
           eta20, eta02, eta30, eta21, eta12, eta03
    """
    x, y, w = grid_to_points(grid)
    if kind == "pa6":
        try:
            eta = normalized_moments(principal_axis_moments(x, y, w, 3))
        except ValueError:      # isotropic second moments: axes undefined
            eta = normalized_moments(central_moments(x, y, w, 3))
        return np.array([eta[k] for k in ((2, 0), (0, 2), (3, 0), (2, 1), (1, 2), (0, 3))])
    eta = normalized_moments(central_moments(x, y, w, 3))
    if kind == "xy":
        return c * np.array([eta[(2, 0)] + eta[(0, 2)],
                             np.hypot(eta[(2, 0)] - eta[(0, 2)], 2 * eta[(1, 1)])])
    phi, skew = absolute_orthogonal_invariants(eta)
    if kind == "hu4":
        return phi[:4]
    if kind == "hu6":
        return phi
    if kind == "hu7":
        return np.append(phi, skew)
    raise ValueError(f"unknown feature kind {kind!r}")


class Scaler:
    """Per-feature standardization fitted on a reference set (no labels needed)."""

    def __init__(self, reference):
        reference = np.asarray(reference, dtype=float)
        self.mean = reference.mean(axis=0)
        self.std = reference.std(axis=0)
        self.std[self.std == 0] = 1.0

    def __call__(self, f):
        return (np.asarray(f) - self.mean) / self.std
