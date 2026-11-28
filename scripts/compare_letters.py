"""Step 3: redo the 26-letter experiment of Section V-B with font-rendered letters.

Each letter is placed on a 16 x 16 field (levels 0..8), X and Y of Eq. 63 are
computed from Eq. 31 moments and multiplied by the scale constant fitted on M
and W.  The font was tuned on M and W only, so the other 24 letters are a
held-out comparison against Table I.

Run from the repository root:  python -m scripts.compare_letters
"""
import itertools

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import pearsonr, spearmanr

from hu.data import TABLE_I
from hu.letters import LETTERS, LetterStyle, render
from hu.moments import central_moments, grid_to_points, normalized_moments
from scripts.check_table1 import paper_scale

SUBCELL = np.arange(-0.5, 0.51, 0.25)


def xy(grid, c):
    m = normalized_moments(central_moments(*grid_to_points(grid), 2))
    return c * (m[(2, 0)] + m[(0, 2)]), c * float(np.hypot(m[(2, 0)] - m[(0, 2)], 2 * m[(1, 1)]))


def letter_points(style, c, shifts=((0.0, 0.0),)):
    """letter -> array of (X, Y), one row per sub-cell shift."""
    return {ch: np.array([xy(render(ch, style, shift=s), c) for s in shifts]) for ch in LETTERS}


def compare(points, held_out):
    paper = np.array([TABLE_I[ch] for ch in held_out])
    ours = np.array([points[ch].mean(axis=0) for ch in held_out])
    out = {}
    for i, name in enumerate("XY"):
        out[name] = (pearsonr(paper[:, i], ours[:, i])[0], spearmanr(paper[:, i], ours[:, i])[0])
    out["mean_dist"] = float(np.mean(np.linalg.norm(paper - ours, axis=1)))
    out["rel_err"] = float(np.mean(np.abs(ours - paper) / paper))
    return out


def main():
    c = paper_scale()
    held_out = [ch for ch in LETTERS if ch not in "MW"]
    shifts = list(itertools.product(SUBCELL, SUBCELL))
    style = LetterStyle()
    pts = letter_points(style, c, shifts)

    print(f"scale constant c = {c:.2f};  style = {style}")
    print("\nletter   paper X    paper Y |  ours X    ours Y   (sd over 25 sub-cell shifts)")
    for ch in LETTERS:
        mean, sd = pts[ch].mean(axis=0), pts[ch].std(axis=0)
        tag = "  (fitted)" if ch in "MW" else ""
        print(f"  {ch}    {TABLE_I[ch][0]:8.3f} {TABLE_I[ch][1]:8.3f} | {mean[0]:8.3f} {mean[1]:8.3f}"
              f"   (+-{sd[0]:.2f}, {sd[1]:.2f}){tag}")

    r = compare(pts, held_out)
    print("\nHeld-out 24 letters vs Table I")
    for name in "XY":
        print(f"  {name}: Pearson r = {r[name][0]:.3f}, Spearman rho = {r[name][1]:.3f}")
    print(f"  mean distance in the (X, Y) plane: {r['mean_dist']:.2f}   mean relative error: {100 * r['rel_err']:.1f}%")

    print("\nSensitivity to the font settings (held-out letters)")
    print("  height condense stroke |  r(X)   r(Y)  rho(X) rho(Y) | mean dist")
    for h, cond, st in itertools.product((10.5, 11.0, 11.5), (0.65, 0.75, 0.85), (0.0, 0.03, 0.06)):
        s = LetterStyle(h, cond, st)
        rr = compare(letter_points(s, c), held_out)
        print(f"  {h:6.1f} {cond:7.2f} {st:6.2f} | {rr['X'][0]:5.2f} {rr['Y'][0]:6.2f} {rr['X'][1]:6.2f} {rr['Y'][1]:6.2f} | {rr['mean_dist']:6.2f}")

    fig, axes = plt.subplots(1, 2, figsize=(12, 5.5), sharex=True, sharey=True)
    paper_pts = {ch: np.array(TABLE_I[ch]) for ch in LETTERS}
    for ax, title, data in ((axes[0], "Table I (original stencils)", paper_pts),
                            (axes[1], "Font-rendered letters (this work)", {ch: pts[ch].mean(axis=0) for ch in LETTERS})):
        for ch, (X, Y) in data.items():
            ax.text(X, Y, ch, ha="center", va="center", fontsize=11,
                    color="#1f3a5f" if ch not in "MW" else "#b3261e", fontweight="bold")
        ax.set_title(title)
        ax.set_xlabel("X = size-normalized mu20 + mu02 (paper units)")
        ax.grid(alpha=0.25)
    axes[0].set_ylabel("Y = size-normalized principal-axis difference")
    axes[0].set_xlim(4, 13)
    axes[0].set_ylim(-0.5, 12.5)
    fig.suptitle("Point representation of the 26 capital letters (compare Fig. 1); M and W in red were used for fitting")
    fig.tight_layout()
    fig.savefig("figures/fig1_replication.png", dpi=150)
    print("\nsaved figures/fig1_replication.png")


if __name__ == "__main__":
    main()
