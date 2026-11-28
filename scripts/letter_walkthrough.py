"""Print every step from a 16 x 16 letter matrix to the paper's X, Y and the
seven invariants, in the order you would do it by hand.

Run from the repository root:
    python -m scripts.letter_walkthrough A          # font-rendered letter
    python -m scripts.letter_walkthrough --grid my_a.txt

A grid file has one matrix row per line, either as digits with '.' for 0
("....2442....") or as space-separated numbers ("0 0 2 4 4 2 0 0").
"""
import argparse
import sys

import numpy as np

from hu.data import FIG2_M, FIG2_W, TABLE_I
from hu.invariants import absolute_orthogonal_invariants
from hu.letters import LETTERS, LetterStyle, render
from hu.moments import central_moments, grid_to_points, normalized_moments
from scripts.check_table1 import paper_scale


def read_grid(path):
    rows = []
    with open(path) as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            if " " in line:
                rows.append([int(tok) for tok in line.split()])
            else:
                rows.append([0 if ch == "." else int(ch) for ch in line])
    if len({len(r) for r in rows}) != 1:
        raise ValueError(f"{path}: every row must have the same number of cells")
    return np.array(rows)


def walkthrough(grid):
    """All intermediate quantities, computed the hand way (row/column sums)."""
    g = np.asarray(grid, dtype=float)
    ys, xs = np.mgrid[0:g.shape[0], 0:g.shape[1]]
    s = {"grid": g.astype(int), "col_sums": g.sum(axis=0), "row_sums": g.sum(axis=1)}
    s["m00"] = g.sum()
    if s["m00"] == 0:
        raise ValueError("the matrix is empty: at least one cell must be nonzero")
    s["m10"] = (xs * g).sum()
    s["m01"] = (ys * g).sum()
    s["xbar"], s["ybar"] = s["m10"] / s["m00"], s["m01"] / s["m00"]
    s["sum_x2"], s["sum_y2"], s["sum_xy"] = (xs**2 * g).sum(), (ys**2 * g).sum(), (xs * ys * g).sum()
    s["mu20"] = s["sum_x2"] - s["m00"] * s["xbar"] ** 2
    s["mu02"] = s["sum_y2"] - s["m00"] * s["ybar"] ** 2
    s["mu11"] = s["sum_xy"] - s["m00"] * s["xbar"] * s["ybar"]
    s["mu"] = central_moments(*grid_to_points(g), 3)
    s["eta"] = normalized_moments(s["mu"])
    e = s["eta"]
    s["c"] = paper_scale()
    s["X_eta"] = e[(2, 0)] + e[(0, 2)]
    s["Y_eta"] = float(np.hypot(e[(2, 0)] - e[(0, 2)], 2 * e[(1, 1)]))
    s["X"], s["Y"] = s["c"] * s["X_eta"], s["c"] * s["Y_eta"]
    s["phi"], s["skew"] = absolute_orthogonal_invariants(e)
    s["theta"] = 0.5 * np.degrees(np.arctan2(2 * s["mu11"], s["mu20"] - s["mu02"]))
    s["symmetry"] = {
        "left-right mirror": np.abs(g[:, ::-1] - g).sum(),
        "top-bottom mirror": np.abs(g[::-1] - g).sum(),
        "half turn": np.abs(np.rot90(g, 2) - g).sum(),
    }
    s["nearest"] = sorted(((np.hypot(s["X"] - X, s["Y"] - Y), k) for k, (X, Y) in TABLE_I.items()))[:4]
    return s


def fmt_grid(g):
    return "\n".join("  " + " ".join(str(v) if v else "." for v in row) for row in g)


def report(s, name=None):
    g = s["grid"]
    out = []
    p = out.append
    p(f"Step 1  The {g.shape[0]} x {g.shape[1]} matrix (column = x, row = y, both from 0; . = 0)")
    p(fmt_grid(g))
    nz_c = [j for j, v in enumerate(s["col_sums"]) if v]
    nz_r = [i for i, v in enumerate(s["row_sums"]) if v]
    p("\nStep 2  Total ink and centre of mass")
    p(f"  column sums, columns {nz_c[0]}-{nz_c[-1]}: {[int(s['col_sums'][j]) for j in range(nz_c[0], nz_c[-1] + 1)]}")
    p(f"  row sums, rows {nz_r[0]}-{nz_r[-1]}:    {[int(s['row_sums'][i]) for i in range(nz_r[0], nz_r[-1] + 1)]}")
    p(f"  m00 = sum of all cells             = {s['m00']:.0f}")
    p(f"  m10 = sum of column x column sum   = {s['m10']:.0f}   ->  x-bar = m10/m00 = {s['xbar']:.4f}")
    p(f"  m01 = sum of row x row sum         = {s['m01']:.0f}   ->  y-bar = m01/m00 = {s['ybar']:.4f}")
    p("\nStep 3  Second-order central moments (Eq. 8), via the hand shortcut")
    p(f"  mu20 = sum x^2*v  - m00*xbar^2      = {s['sum_x2']:.0f} - {s['m00'] * s['xbar']**2:.1f} = {s['mu20']:.2f}")
    p(f"  mu02 = sum y^2*v  - m00*ybar^2      = {s['sum_y2']:.0f} - {s['m00'] * s['ybar']**2:.1f} = {s['mu02']:.2f}")
    p(f"  mu11 = sum xy*v   - m00*xbar*ybar   = {s['sum_xy']:.0f} - {s['m00'] * s['xbar'] * s['ybar']:.1f} = {s['mu11']:.2f}")
    e = s["eta"]
    p(f"\nStep 4  Remove size (Eq. 31): divide by m00^2 = {s['m00']**2:.0f}")
    p(f"  eta20 = {e[(2, 0)]:.6f}   eta02 = {e[(0, 2)]:.6f}   eta11 = {e[(1, 1)]:.6f}")
    p("\nStep 5  The paper's two features (Eq. 63)")
    p(f"  X = eta20 + eta02                          = {s['X_eta']:.6f}")
    p(f"  Y = sqrt((eta20 - eta02)^2 + 4 eta11^2)    = {s['Y_eta']:.6f}")
    p(f"  times the unit constant c = {s['c']:.1f} (fitted on the paper's M and W):  X = {s['X']:.3f}, Y = {s['Y']:.3f}")
    if name in TABLE_I:
        Xp, Yp = TABLE_I[name]
        p(f"  Table I for {name}: X = {Xp:.4f}, Y = {Yp:.4f}  "
          f"(ours differs by {100 * (s['X'] / Xp - 1):+.0f}% and {100 * (s['Y'] / Yp - 1):+.0f}%)")
    if g.shape != (16, 16):
        p("  note: Table I was made on a 16 x 16 field, so comparisons with it are only rough here")
    p("\nStep 6  Recognize with two features: nearest letters in Table I")
    p("  " + ", ".join(f"{k} ({d:.2f})" for d, k in s["nearest"]))
    mu = s["mu"]
    p("\nStep 7  Third-order moments and the seven invariants (Eqs. 61-62, on size-normalized moments)")
    p("  mu30 = {:.2f}  mu21 = {:.2f}  mu12 = {:.2f}  mu03 = {:.2f}".format(
        mu[(3, 0)], mu[(2, 1)], mu[(1, 2)], mu[(0, 3)]))
    for i, v in enumerate(s["phi"], start=1):
        p(f"  phi{i} = {v: .4e}")
    p(f"  skew = {s['skew']: .4e}   (flips sign for the mirror image)")
    p("\nStep 8  Symmetry and principal axes")
    total = s["m00"]
    for label, diff in s["symmetry"].items():
        p(f"  {label:18s}: cells differ by {diff:.0f} of {total:.0f} units of ink"
          + ("  (exactly symmetric)" if diff == 0 else ""))
    if abs(s["mu11"]) < 1e-9 and abs(s["mu20"] - s["mu02"]) < 1e-9:
        p("  principal axes (Eq. 59): undefined, the second moments are the same in every direction")
    else:
        p(f"  principal axes (Eq. 59): tan 2theta = 2 mu11/(mu20 - mu02)  ->  theta = {s['theta']:.1f} degrees")
    if s["symmetry"]["half turn"] == 0:
        p("  A half-turn symmetric pattern has all odd-order moments equal to 0, so phi3-phi6 and the skew")
        p("  invariant are 0 and only phi1, phi2 (equivalently X, Y) can tell it apart. The axis line")
        p("  is found, but the paper's rule mu'30 > 0 cannot pick its direction because mu'30 = 0.")
    return "\n".join(out)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("letter", nargs="?", help="a capital letter A-Z to render from the font")
    ap.add_argument("--grid", help="text file with your own matrix instead of a rendered letter")
    ap.add_argument("--paper", action="store_true",
                    help="use the paper's own Fig. 2 matrix (only M and W were published)")
    ap.add_argument("--name", help="letter to compare with in Table I when using --grid")
    args = ap.parse_args(argv)

    if args.grid:
        grid, name = read_grid(args.grid), (args.name or "").upper() or None
    elif args.letter and args.letter.upper() in LETTERS:
        name = args.letter.upper()
        if args.paper:
            if name not in "MW":
                ap.error("the paper only published the matrices for M and W")
            grid = FIG2_M if name == "M" else FIG2_W
        else:
            grid = render(name, LetterStyle())
    else:
        ap.error("give a letter A-Z, or --grid FILE")
    try:
        print(report(walkthrough(grid), name))
    except ValueError as exc:
        sys.exit(f"error: {exc}")


if __name__ == "__main__":
    main()
