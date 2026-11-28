"""Step 1: recompute X and Y (Eq. 63) from the digitized M and W of Fig. 2 and
compare with Table I, then sanity-check Table I itself.

Run from the repository root:  python -m scripts.check_table1
"""
import numpy as np

from hu.data import FIG2_M, FIG2_W, TABLE_I
from hu.moments import central_moments, grid_to_points, normalized_moments


def xy_from_grid(grid, normalize=True):
    """X = mu20 + mu02, Y = sqrt((mu20 - mu02)^2 + 4 mu11^2) (Eq. 63).

    With normalize=True the moments are first size-normalized by Eq. 31
    (mu_pq / mu_00^2 for second order)."""
    mu = central_moments(*grid_to_points(grid), 2)
    m = normalized_moments(mu) if normalize else mu
    return m[(2, 0)] + m[(0, 2)], float(np.hypot(m[(2, 0)] - m[(0, 2)], 2 * m[(1, 1)]))


def paper_scale():
    """Constant c with Table I ~ c * (Eq. 31 value), fitted on M and W (geometric mean)."""
    ratios = []
    for name, grid in (("M", FIG2_M), ("W", FIG2_W)):
        X, Y = xy_from_grid(grid)
        ratios += [TABLE_I[name][0] / X, TABLE_I[name][1] / Y]
    return float(np.exp(np.mean(np.log(ratios))))


def main():
    print("Fig. 2 grids vs Table I")
    print(f"{'':3}{'mu00':>7}{'X (Eq.31)':>12}{'Y (Eq.31)':>12}"
          f"{'X paper':>10}{'Y paper':>10}{'paper/ours X':>14}{'paper/ours Y':>14}")
    ours, scale = {}, {}
    for name, grid in (("M", FIG2_M), ("W", FIG2_W)):
        X, Y = xy_from_grid(grid)
        Xp, Yp = TABLE_I[name]
        ours[name] = (X, Y)
        scale[name] = (Xp / X, Yp / Y)
        print(f"{name:3}{grid.sum():7d}{X:12.5f}{Y:12.5f}{Xp:10.4f}{Yp:10.4f}"
              f"{Xp / X:14.2f}{Yp / Y:14.2f}")

    ratios = np.array([scale["M"][0], scale["M"][1], scale["W"][0], scale["W"][1]])
    c = float(np.exp(np.mean(np.log(ratios))))
    print(f"\nSingle scale constant c = {c:.2f} (geometric mean); "
          f"residuals of c * ours vs paper: "
          + ", ".join(f"{100 * (c / r - 1):+.2f}%" for r in ratios))

    print("\nScale-free checks (the paper's units are unspecified)")
    for label, i in (("X", 0), ("Y", 1)):
        r_paper = TABLE_I["M"][i] / TABLE_I["W"][i]
        r_ours = ours["M"][i] / ours["W"][i]
        # exponent g in mu00^-g that would reproduce the paper's M/W ratio
        raw = {n: xy_from_grid(g, normalize=False)[i] for n, g in (("M", FIG2_M), ("W", FIG2_W))}
        mass = {"M": FIG2_M.sum(), "W": FIG2_W.sum()}
        g = np.log((raw["M"] / raw["W"]) / r_paper) / np.log(mass["M"] / mass["W"])
        print(f"  {label}: M/W ratio paper {r_paper:.4f}  ours {r_ours:.4f}  "
              f"(off by {100 * (r_ours / r_paper - 1):+.2f}%)  implied mu00 exponent {g:.3f}")
    print("  Eq. 31 prescribes an exponent of 2 for second-order moments.")

    print("\nTable I consistency")
    bad = [k for k, (X, Y) in TABLE_I.items() if Y > X]
    print(f"  letters with Y > X (impossible, Y = l1 - l2 <= l1 + l2 = X): {bad or 'none'}")
    print("  letter   X       Y     principal variances (X+Y)/2, (X-Y)/2   elongation Y/X")
    for k, (X, Y) in sorted(TABLE_I.items(), key=lambda kv: kv[1][1] / kv[1][0]):
        print(f"  {k:>4} {X:7.3f} {Y:7.3f}   {(X + Y) / 2:8.3f} {(X - Y) / 2:8.3f}   {Y / X:10.3f}")


if __name__ == "__main__":
    main()
