"""Step 4: the learning programs of Sections V-A and V-C on font-rendered letters.

Everything here is new data (the paper reports no accuracy figure), so the
numbers describe how the paper's method behaves in this setup; they are not
replicated values.

Run from the repository root:  python -m scripts.run_recognition
"""
import csv
import os
import time
from collections import Counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from hu.features import Scaler, extract
from hu.letters import LETTERS, LetterStyle, random_render, render
from hu.recognizers import ImprovedModel, SimpleModel
from scripts.check_table1 import paper_scale

STYLE = LetterStyle()
RESOLUTIONS = (16, 32, 50)
SUPERSAMPLE = {16: 8, 32: 6, 50: 4}
MODES = ("shift", "similarity")
SEEDS = range(6)
K_TRAIN, K_TEST = 10, 20

# (label, feature kind, standardize?)
CONFIGS = [
    ("xy raw (paper, P=2)", "xy", False),
    ("hu6 raw (paper, P=6)", "hu6", False),
    ("xy z-scored", "xy", True),
    ("hu4 z-scored", "hu4", True),
    ("hu6 z-scored", "hu6", True),
    ("hu7 z-scored", "hu7", True),
    ("principal axes z-scored", "pa6", True),
]
C = paper_scale()


def all_kinds(grid):
    hu7 = extract(grid, "hu7")
    return {"xy": extract(grid, "xy", C), "hu4": hu7[:4], "hu6": hu7[:6], "hu7": hu7,
            "pa6": extract(grid, "pa6")}


def build(n, mode, seed):
    """Feature vectors for one random draw: canonical, train and test samples."""
    rng = np.random.default_rng(1000 * seed + n + (7 if mode == "similarity" else 0))
    ss = SUPERSAMPLE[n]
    data = {}
    for ch in LETTERS:
        data[ch] = {
            "canon": all_kinds(render(ch, STYLE, n=n, supersample=ss)),
            "train": [all_kinds(random_render(ch, STYLE, n, rng, mode, ss)) for _ in range(K_TRAIN)],
            "test": [all_kinds(random_render(ch, STYLE, n, rng, mode, ss)) for _ in range(K_TEST)],
        }
    return data


def prepare(data, kind, z):
    """Select one feature kind; optionally standardize with the canonical letters."""
    scale = Scaler([data[ch]["canon"][kind] for ch in LETTERS]) if z else (lambda f: np.asarray(f))
    return {ch: {"canon": scale(v["canon"][kind]),
                 "train": [scale(f[kind]) for f in v["train"]],
                 "test": [scale(f[kind]) for f in v["test"]]} for ch, v in data.items()}


def evaluate(feats, rng, confusions=None, curve=None):
    """One-shot nearest neighbour and the improved model, on one prepared draw."""
    tests = [(ch, f) for ch in LETTERS for f in feats[ch]["test"]]

    one = SimpleModel()
    for ch in LETTERS:
        one.learn(feats[ch]["canon"], ch)
    nn_acc = np.mean([one.classify(f) == ch for ch, f in tests])

    stream = [(ch, f) for ch in LETTERS for f in feats[ch]["train"]]
    order = rng.permutation(len(stream))
    strict, loose = ImprovedModel(), ImprovedModel(fallback=True)
    outcome = []                                   # online outcome of the strict model
    for i in order:
        ch, f = stream[i]
        guess = strict.classify(f)
        outcome.append("right" if guess == ch else "reject" if guess is None else "wrong")
        strict.learn(f, ch)
        loose.learn(f, ch)
    if curve is not None:
        curve.append(outcome)

    res = Counter()
    for ch, f in tests:
        g = strict.classify(f)
        res["right" if g == ch else "reject" if g is None else "wrong"] += 1
        g2 = loose.classify(f)
        res["fb_right"] += g2 == ch
        if confusions is not None and g2 != ch:
            confusions[(ch, g2)] += 1
    t = len(tests)
    return {"oneshot": nn_acc, "right": res["right"] / t, "wrong": res["wrong"] / t,
            "reject": res["reject"] / t, "fallback": res["fb_right"] / t}


def spread_in_paper_units(data):
    """Distance of each sample from its letter's mean in the (X, Y) plane."""
    med_max, med_mean = [], []
    for ch in LETTERS:
        pts = np.array([f["xy"] for f in data[ch]["train"] + data[ch]["test"]])
        d = np.linalg.norm(pts - pts.mean(axis=0), axis=1)
        med_max.append(d.max())
        med_mean.append(d.mean())
    return float(np.median(med_max)), float(np.median(med_mean))


def strictly_similar_check():
    """Section V-B: patterns that are exactly similar after digitization (whole-cell
    shifts, quarter turns, mirror images) must give identical features."""
    worst = {"xy": 0.0, "hu6": 0.0}
    for ch in LETTERS:
        g = np.pad(render(ch, STYLE, n=16), 3)           # zero margin so a shift loses nothing
        base = {k: extract(g, k, C) for k in worst}
        variants = [np.roll(g, (2, 1), axis=(0, 1)), np.rot90(g, 1), np.rot90(g, 2),
                    np.rot90(g, 3), g[:, ::-1]]
        for v in variants:
            for k in worst:
                f = extract(v, k, C)
                scale = np.maximum(np.abs(base[k]), 1e-9 * np.abs(base[k]).max())
                worst[k] = max(worst[k], float(np.max(np.abs(f - base[k]) / scale)))
    return worst


def main():
    t0 = time.time()
    exact = strictly_similar_check()
    print("Exactly similar after digitization (shift, 90/180/270 turns, mirror), 26 letters:")
    print(f"  largest relative change in the features: xy {exact['xy']:.1e}, hu6 {exact['hu6']:.1e}\n")
    rows, conf, curves, spreads = [], {}, {}, {}
    for n in RESOLUTIONS:
        for mode in MODES:
            runs = {label: [] for label, _, _ in CONFIGS}
            sp = []
            for seed in SEEDS:
                data = build(n, mode, seed)
                sp.append(spread_in_paper_units(data))
                for label, kind, z in CONFIGS:
                    feats = prepare(data, kind, z)
                    c = conf.setdefault((n, mode, label), Counter())
                    cv = curves.setdefault((n, mode, label), [])
                    runs[label].append(evaluate(feats, np.random.default_rng(seed), c, cv))
            spreads[(n, mode)] = np.median(np.array(sp), axis=0)
            for label, _, _ in CONFIGS:
                agg = {k: (np.mean([r[k] for r in runs[label]]), np.std([r[k] for r in runs[label]]))
                       for k in runs[label][0]}
                rows.append((n, mode, label, agg))
            print(f"  done n={n} mode={mode}  ({time.time() - t0:.0f}s)", flush=True)

    os.makedirs("results", exist_ok=True)
    with open("results/recognition.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["resolution", "pose", "features", "oneshot_acc", "oneshot_sd",
                    "improved_correct", "improved_wrong", "improved_not_learned",
                    "improved_fallback_acc", "improved_fallback_sd"])
        for n, mode, label, a in rows:
            w.writerow([n, mode, label, f"{a['oneshot'][0]:.4f}", f"{a['oneshot'][1]:.4f}",
                        f"{a['right'][0]:.4f}", f"{a['wrong'][0]:.4f}", f"{a['reject'][0]:.4f}",
                        f"{a['fallback'][0]:.4f}", f"{a['fallback'][1]:.4f}"])

    print(f"\n26 letters, {K_TRAIN} training and {K_TEST} test samples per letter, {len(SEEDS)} random draws (mean +- sd)")
    print("one-shot = nearest neighbour after seeing each letter once in its canonical pose;")
    print("improved = Eqs. 67-73 trained online; 'not learned' = no sphere contains the pattern;")
    print("fallback = same model forced to answer (smallest d/N over all letters)\n")
    for mode in MODES:
        for n in RESOLUTIONS:
            print(f"pose={mode:10s} n={n:2d}  median spread of one letter in the (X,Y) plane: "
                  f"max {spreads[(n, mode)][0]:.2f}, mean {spreads[(n, mode)][1]:.2f}")
            print(f"  {'features':26s} {'one-shot':>12s} {'improved: right':>16s} {'wrong':>7s} {'not learned':>12s} {'fallback':>12s}")
            for nn, md, label, a in rows:
                if (nn, md) == (n, mode):
                    print(f"  {label:26s} {a['oneshot'][0]:6.3f}+-{a['oneshot'][1]:.3f}"
                          f" {a['right'][0]:10.3f}      {a['wrong'][0]:7.3f} {a['reject'][0]:10.3f}"
                          f"   {a['fallback'][0]:6.3f}+-{a['fallback'][1]:.3f}")
            print()

    print("Most frequent confusions (forced answers), true -> predicted, summed over draws")
    for key in ((50, "similarity", "hu7 z-scored"), (16, "similarity", "hu6 z-scored"),
                (16, "similarity", "xy raw (paper, P=2)"), (16, "shift", "xy raw (paper, P=2)")):
        top = ", ".join(f"{a}->{b} ({k})" for (a, b), k in conf[key].most_common(8)) or "none"
        print(f"  n={key[0]:2d} {key[1]:10s} {key[2]:22s}: {top}")

    os.makedirs("figures", exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), sharey=True)
    colors = ["#222222", "#8a8a8a", "#1f6fb4", "#2a9d8f", "#c1782d", "#a23b72", "#7a5195"]
    for ax, mode in zip(axes, MODES):
        for (label, _, _), col in zip(CONFIGS, colors):
            ys = [next(a["fallback"][0] for nn, md, lb, a in rows if (nn, md, lb) == (n, mode, label))
                  for n in RESOLUTIONS]
            ax.plot(RESOLUTIONS, ys, marker="o", color=col, label=label,
                    linestyle="--" if "raw" in label else "-")
        ax.set_xscale("log", base=2)
        ax.set_xticks(RESOLUTIONS, [f"{n}x{n}" for n in RESOLUTIONS])
        ax.set_title("translation only" if mode == "shift" else "translation, rotation and size")
        ax.set_xlabel("grid resolution")
        ax.grid(alpha=0.25)
        ax.set_ylim(0, 1.02)
    axes[0].set_ylabel("accuracy over 26 letters (forced answer)")
    axes[1].legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig("figures/recognition_accuracy.png", dpi=150)

    fig, ax = plt.subplots(figsize=(6.5, 4.4))
    for label, col in (("xy raw (paper, P=2)", "#222222"), ("hu6 z-scored", "#c1782d")):
        arr = np.array(curves[(16, "similarity", label)])      # draws x stream
        correct = (arr == "right").mean(axis=0)
        reject = (arr == "reject").mean(axis=0)
        k = 26
        smooth = lambda v: np.convolve(v, np.ones(k) / k, mode="valid")
        ax.plot(smooth(correct), color=col, label=f"{label}: identified correctly")
        ax.plot(smooth(reject), color=col, linestyle=":", label=f"{label}: 'not learned'")
    ax.set_xlabel("training sample number (moving average over 26)")
    ax.set_ylabel("fraction of samples")
    ax.set_title("Online learning, Eqs. 67-73, 16x16, rotation + size")
    ax.legend(fontsize=7)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig("figures/learning_curve.png", dpi=150)
    print(f"\nsaved results/recognition.csv, figures/recognition_accuracy.png, figures/learning_curve.png"
          f"  ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
