"""
plot_emergence.py: overlay the hierarchical, flat and matched-MI-control
training curves of the three mechanistic metrics (paper Fig. 1).

Reads the curves.json files written by significance_test.py:

    python plot_emergence.py --flat results/fig3/curves.json \
                             --control results/fig4/curves.json --out fig1.pdf

Hierarchical curves are taken from the --flat run (10 seeds).  Shaded bands are
±1 std over seeds.

Added for the release: the paper's Fig. 1 was assembled from the
training_curves_mean.svg outputs of the two significance runs.
"""
from __future__ import annotations

import argparse
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PANELS = [("induction", "Induction head"),
          ("function_vector", "Function vectors"),
          ("headwise_hydra", "Hydra effect")]


def _band(ax, steps, runs, key, label, color):
    arr = np.array([r[key] for r in runs], dtype=float)
    n = min(len(steps), arr.shape[1])
    mean, std = arr[:, :n].mean(0), arr[:, :n].std(0)
    ax.plot(steps[:n], mean, color=color, lw=2, label=label)
    ax.fill_between(steps[:n], mean - std, mean + std, color=color, alpha=0.2)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--flat", required=True, help="curves.json of the --contrast flat run")
    ap.add_argument("--control", help="curves.json of the --contrast control run")
    ap.add_argument("--out", default="fig1_emergence.pdf")
    args = ap.parse_args()

    flat = json.load(open(args.flat))
    ctrl = json.load(open(args.control)) if args.control else None
    steps = np.array(flat["eval_steps"])

    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6), constrained_layout=True)
    for ax, (key, title) in zip(axes, PANELS):
        _band(ax, steps, flat["hierarchical"], key, "Hierarchical", "#2a6fdb")
        _band(ax, steps, flat["flat"], key, "Flat", "#e4572e")
        if ctrl is not None:
            _band(ax, np.array(ctrl["eval_steps"]), ctrl["control"], key,
                  "Control (matched MI)", "#7a7a7a")
        ax.set_title(title)
        ax.set_xlabel("Training step")
        ax.grid(alpha=0.3)
    axes[0].legend(fontsize=8)
    fig.savefig(args.out)
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
