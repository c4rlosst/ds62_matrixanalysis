"""The two learning programs of Section V.

Both learn pattern names from feature vectors and answer either a name or None
("I do not know" / "not yet learned").
"""
import numpy as np


class SimpleModel:
    """Section V-A: one stored point per name, nearest point wins (Eqs. 64-66).

    level is the recognition level L: if the nearest point is farther than L the
    pattern is not recognised.  alpha enables the performance-improving rule of
    Eq. 66, which moves the stored point of a told name toward each new sample
    by 1/alpha; with alpha=None stored points never move.
    """

    def __init__(self, level=np.inf, alpha=None):
        self.level, self.alpha = level, alpha
        self.names, self.points = [], []

    def classify(self, f):
        if not self.names:
            return None
        d = np.linalg.norm(np.asarray(self.points) - f, axis=1)
        k = int(np.argmin(d))
        return self.names[k] if d[k] <= self.level else None

    def learn(self, f, name):
        f = np.asarray(f, dtype=float)
        if name not in self.names:
            self.names.append(name)
            self.points.append(f.copy())
        elif self.alpha is not None:
            i = self.names.index(name)
            a = self.alpha
            self.points[i] = ((a - 1) * self.points[i] + f) / a   # Eq. 66


class ImprovedModel:
    """Section V-C: a spherical recognition region per name (Eqs. 67-73).

    Each name keeps the mean X_i of its samples, their number N_i and a radius
    L_i that grows to cover every sample seen (Eq. 68).  A pattern is a
    candidate for name i if d_i <= L_i; the candidate with the smallest
    D_i = d_i / N_i wins (Eqs. 70-73).  With no candidate the answer is None,
    unless fallback=True, in which case the smallest D_i over all names is used.
    initial_radius is the L_i given to a name after its first sample (the paper
    does not say; 0 is the literal reading).
    """

    def __init__(self, fallback=False, initial_radius=0.0):
        self.fallback, self.initial_radius = fallback, initial_radius
        self.names, self.mean, self.radius, self.count = [], [], [], []

    def classify(self, f):
        if not self.names:
            return None
        f = np.asarray(f, dtype=float)
        d = np.linalg.norm(np.asarray(self.mean) - f, axis=1)
        inside = d <= np.asarray(self.radius)
        D = d / np.asarray(self.count)
        if inside.any():
            D = np.where(inside, D, np.inf)
        elif not self.fallback:
            return None
        return self.names[int(np.argmin(D))]

    def learn(self, f, name):
        f = np.asarray(f, dtype=float)
        if name not in self.names:
            self.names.append(name)
            self.mean.append(f.copy())
            self.radius.append(self.initial_radius)
            self.count.append(1)
            return
        i = self.names.index(name)
        n = self.count[i]
        self.mean[i] = (n * self.mean[i] + f) / (n + 1)               # Eq. 67
        self.count[i] = n + 1
        self.radius[i] = max(self.radius[i], float(np.linalg.norm(self.mean[i] - f)))  # Eq. 68
