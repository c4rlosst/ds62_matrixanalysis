"""Fit the three LetterStyle parameters on the digitized M and W of Fig. 2.

Only these two letters have a published grid, so only they are used; the other
24 letters of Table I stay untouched for the comparison in compare_letters.py.
Each letter is allowed its own sub-cell shift because the figure does not say
where the stencil sat on the matrix.

Run from the repository root:  python -m scripts.calibrate_font
"""
import itertools

import numpy as np

from hu.data import FIG2_M, FIG2_W
from hu.letters import LetterStyle, coverage, quantize

REFINE = np.arange(-0.5, 0.51, 0.125)


def centroid(grid):
    ys, xs = np.mgrid[0:grid.shape[0], 0:grid.shape[1]]
    return np.array([(xs * grid).sum(), (ys * grid).sum()]) / grid.sum()


def best_shift_error(letter, target, style):
    """Centroid-align the render to the target, then search a fine local window."""
    base = coverage(letter, style, supersample=6)
    dx0, dy0 = centroid(target) - centroid(base)
    best = (np.inf, None)
    for dx, dy in itertools.product(dx0 + REFINE, dy0 + REFINE):
        grid = quantize(coverage(letter, style, shift=(dx, dy), supersample=6))
        err = np.mean((grid - target) ** 2)
        if err < best[0]:
            best = (err, (round(float(dx), 3), round(float(dy), 3)))
    return best


def main():
    results = []
    for height, condense, stroke in itertools.product(
            (10.5, 11.0, 11.5, 12.0, 12.5, 13.0),
            (0.55, 0.65, 0.75, 0.85, 0.95),
            (0.0, 0.03, 0.06, 0.09)):
        style = LetterStyle(height, condense, stroke)
        eM, sM = best_shift_error("M", FIG2_M, style)
        eW, sW = best_shift_error("W", FIG2_W, style)
        results.append(((eM + eW) / 2, eM, eW, style, sM, sW))
    results.sort(key=lambda r: r[0])
    print("mean squared grid error (levels 0..8) on M and W, best 8 settings")
    for tot, eM, eW, st, sM, sW in results[:8]:
        print(f"  height={st.height:5.1f} condense={st.condense:.2f} stroke={st.stroke:.2f}"
              f"  err M={eM:6.2f} W={eW:6.2f} mean={tot:6.2f}  shifts M={sM} W={sW}")
    blank = np.mean(FIG2_M ** 2), np.mean(FIG2_W ** 2)
    print(f"  (an all-blank grid would score {blank[0]:.1f} and {blank[1]:.1f})")


if __name__ == "__main__":
    main()
