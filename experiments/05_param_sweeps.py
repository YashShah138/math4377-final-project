"""Experiment 05: how do init scale and learning rate change the outcome?

One factor at a time. For each setting, trains many networks that differ only
in their random seed, and records the fraction that solve XOR and how many
gradient descent steps the solved runs needed.

    init scale  : weights drawn from N(0, scale^2), for k = 3 and k = 5
    learning rate: for k = 3

Everything else stays at the baseline (scale 0.5, lr 0.5, 5000 steps).
Note that a run "not solved" within the step budget may simply be slow
(very small learning rate); the table separates this from genuine failure by
also reporting the median steps to solve.

Writes  results/tables/param_sweeps.csv
        results/figures/param_sweeps.png

Usage:  PYTHONPATH=. python experiments/05_param_sweeps.py --seeds 100 --workers 2
"""

import argparse
import os
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from src.sweeps import run_many, wilson_interval, write_csv
matplotlib.use("Agg")

SCALES = [0.01, 0.03, 0.1, 0.3, 0.5, 1.0, 2.0, 5.0]
LRS = [0.01, 0.03, 0.1, 0.3, 0.5, 1.0, 2.0, 5.0]

def summarize(rows):
    solved = np.array([r["solved"] for r in rows])
    lo, hi = wilson_interval(int(solved.sum()), len(rows))
    steps = [r["steps_to_solve"] for r in rows if r["solved"]]
    med = float(np.median(steps)) if steps else float("nan")
    return solved.mean(), lo, hi, med

def sweep(name, values, make_config, seeds, workers):
    out = []
    for v in values:
        rows = run_many([make_config(v, s) for s in range(seeds)], workers=workers)
        out.append((v, rows, summarize(rows)))
    print(f"\n{name}")
    print(f"{'value':>8}{'solved':>9}{'95% CI':>16}{'median steps':>14}")
    for v, _, (p, lo, hi, med) in out:
        print(f"{v:8g}{p:9.1%}   [{lo:5.1%}, {hi:5.1%}]{med:14.0f}")
    return out

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, default=100)
    parser.add_argument("--steps", type=int, default=5000)
    parser.add_argument("--base-scale", type=float, default=0.5)
    parser.add_argument("--base-lr", type=float, default=0.5)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--table", default="results/tables/param_sweeps.csv")
    parser.add_argument("--out", default="results/figures/param_sweeps.png")
    args = parser.parse_args()

    def scale_cfg(k):
        return lambda v, s: dict(
                            k=k, scale=v, lr=args.base_lr, steps=args.steps, seed=s)

    scale3 = sweep("init scale, k = 3", SCALES, scale_cfg(3), args.seeds, args.workers)
    scale5 = sweep("init scale, k = 5", SCALES, scale_cfg(5), args.seeds, args.workers)
    lr3 = sweep("learning rate, k = 3", LRS,
                lambda v, s: dict(k=3, scale=args.base_scale, lr=v,
                                  steps=args.steps, seed=s),
                args.seeds, args.workers)

    all_rows = [r for out in (scale3, scale5, lr3) for _, rows, _ in out for r in rows]
    os.makedirs(os.path.dirname(args.table), exist_ok=True)
    write_csv(args.table, all_rows)

    fig, axes = plt.subplots(2, 2, figsize=(11, 8))

    def success_panel(ax, series, xlabel, title):
        for label, out, color in series:
            xs = [v for v, _, _ in out]
            p = np.array([s[0] for _, _, s in out])
            lo = np.array([s[1] for _, _, s in out])
            hi = np.array([s[2] for _, _, s in out])
            ax.errorbar(xs, p, yerr=[p - lo, hi - p], fmt="o-", capsize=3,
                        color=color, label=label)
        ax.set_xscale("log")
        ax.set_xlabel(xlabel)
        ax.set_ylabel("fraction of seeds that solve XOR")
        ax.set_ylim(-0.03, 1.05)
        ax.set_title(title, fontsize=10)
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3, which="both")

    def speed_panel(ax, series, xlabel, title):
        for label, out, color in series:
            xs = [v for v, _, _ in out]
            med = [s[3] for _, _, s in out]
            ax.plot(xs, med, "o-", color=color, label=label)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel(xlabel)
        ax.set_ylabel("median steps to solve (solved runs)")
        ax.set_title(title, fontsize=10)
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3, which="both")

    scale_series = [("k = 3", scale3, "#c0392b"), ("k = 5", scale5, "#2b6cb0")]
    success_panel(axes[0, 0], scale_series, "init scale (std of weights)",
                  "A. Larger initial weights solve XOR less reliably")
    speed_panel(axes[0, 1], scale_series, "init scale (std of weights)",
                "B. ...but leave the plateau faster")
    success_panel(axes[1, 0], [("k = 3", lr3, "#c0392b")], "learning rate",
                  "C. Learning rate (tiny: out of step budget; huge: unstable)")
    speed_panel(axes[1, 1], [("k = 3", lr3, "#c0392b")], "learning rate",
                "D. Larger learning rate, fewer steps")
    fig.suptitle(f"{args.seeds} random initializations per setting", fontsize=11)
    fig.tight_layout()
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    fig.savefig(args.out, dpi=200)
    print(f"\nsaved {args.out}")

if __name__ == "__main__":
    main()