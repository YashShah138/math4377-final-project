"""Experiment 04: how much does the random seed matter?

Trains many networks that differ ONLY in their random initialization (same
data, same architecture, same learning rate, same deterministic full-batch
gradient descent), for several hidden-layer widths. Reports the distribution
of test accuracies and the fraction of runs that solve XOR. The same sweep is
repeated with identical initialization (all hidden units start equal; the seed
only picks the shared values) so the two can be compared over repeated trials.

Writes   results/tables/seed_sweep.csv            (both inits, `init` column)
         results/figures/seed_sweep.png           (random init: distributions, success rate)
         results/figures/boundaries.png           (random init: a failed and a successful run)
         results/figures/identical_vs_random.png  (both inits overlaid)

Usage:  PYTHONPATH=. python experiments/04_seed_sweep.py --seeds 200 --workers 2
"""

import argparse
import os
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from src import baseline
from src.data import make_xor_splits
from src.model import predict
from src.sweeps import INITS, run_many, run_one, wilson_interval, write_csv
from src.train import train
matplotlib.use("Agg")

def draw_boundary(ax, predict_fn, X, y, title):
    xs = np.linspace(-0.7, 1.7, 300)
    xx, yy = np.meshgrid(xs, xs)
    zz = predict_fn(np.column_stack([xx.ravel(), yy.ravel()])).reshape(xx.shape)
    ax.contourf(xx, yy, zz, levels=[-0.5, 0.5, 1.5], colors=["#cfe0f3", "#f6d5c8"])
    ax.scatter(*X[y == 0].T, s=10, c="#2b6cb0")
    ax.scatter(*X[y == 1].T, s=10, c="#c0502d")
    ax.set_aspect("equal")
    ax.set_xlabel("$x_1$")
    ax.set_ylabel("$x_2$")
    ax.set_title(title, fontsize=10)

def print_table(title, by_width):
    print(title)
    print(f"{'k':>3}{'solved':>9}{'95% CI':>17}{'test acc: mean':>16}{'min':>7}"
          f"{'max':>7}{'solved only':>13}{'mean loss':>11}{'median gap':>12}")
    stats = {}
    for k, rows in by_width.items():
        solved = np.array([r["solved"] for r in rows])
        acc = np.array([r["test_acc"] for r in rows])
        loss = np.array([r["final_train_loss"] for r in rows])
        gap = np.array([r["final_gap"] for r in rows])
        lo, hi = wilson_interval(int(solved.sum()), len(rows))
        stats[k] = (solved.mean(), lo, hi)
        mean_solved = acc[solved].mean() if solved.any() else float("nan")
        print(f"{k:>3}{solved.mean():9.1%}   [{lo:5.1%}, {hi:5.1%}]"
              f"{acc.mean():13.3f}{acc.min():10.3f}{acc.max():7.3f}"
              f"{mean_solved:13.3f}{loss.mean():11.4f}{np.median(gap):12.2e}")
    return stats

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, default=200)
    parser.add_argument("--widths", type=int, nargs="+", default=[2, 3, 5, 10])
    parser.add_argument("--inits", nargs="+", default=["random", "identical"],
                        choices=list(INITS))
    parser.add_argument("--scale", type=float, default=0.5)
    parser.add_argument("--lr", type=float, default=0.5)
    parser.add_argument("--steps", type=int, default=5000)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--table", default="results/tables/seed_sweep.csv")
    parser.add_argument("--out", default="results/figures/seed_sweep.png")
    parser.add_argument("--out-boundaries", default="results/figures/boundaries.png")
    parser.add_argument("--out-compare", default="results/figures/identical_vs_random.png")
    args = parser.parse_args()

    by_init = {}
    for init in args.inits:
        by_init[init] = {}
        for k in args.widths:
            configs = [dict(k=k, scale=args.scale, lr=args.lr, steps=args.steps,
                            seed=s, init=init) for s in range(args.seeds)]
            by_init[init][k] = run_many(configs, workers=args.workers)

    all_rows = [r for by_width in by_init.values()
                for rows in by_width.values() for r in rows]
    os.makedirs(os.path.dirname(args.table), exist_ok=True)
    write_csv(args.table, all_rows)
    print(f"saved {args.table}")

    print(f"{args.seeds} seeds per width, scale={args.scale}, lr={args.lr}, "
          f"steps={args.steps}")
    stats_by_init = {}
    for init, by_width in by_init.items():
        stats_by_init[init] = print_table(f"\n{init} initialization", by_width)

    if "identical" in by_init:
        # Identical units can only separate through rounding noise; list any
        # run that did (solved, or units measurably apart at the end)
        escaped = [r for rows in by_init["identical"].values() for r in rows
                   if r["solved"] or r["final_gap"] > 1e-6]
        print(f"\nidentical runs that escaped the symmetric plateau: {len(escaped)}")
        for r in escaped:
            print(f"  k = {r['k']}, seed {r['seed']}: final loss "
                  f"{r['final_train_loss']:.4f}, final gap {r['final_gap']:.3e}, "
                  f"test acc {r['test_acc']:.3f}, solved {r['solved']}")

    if "random" in by_init:
        plot_random(args, by_init["random"], stats_by_init["random"])
    if "random" in by_init and "identical" in by_init:
        plot_compare(args, by_init, stats_by_init)

def plot_random(args, by_width, stats):
    # Figure 1: accuracy distributions and success rate versus width
    fig = plt.figure(figsize=(12, 6.8))
    gs = fig.add_gridspec(2, len(args.widths))
    bins = np.arange(0.70, 1.0075, 0.01)
    first = None
    for i, (k, rows) in enumerate(by_width.items()):
        ax = fig.add_subplot(gs[0, i], sharey=first)
        first = first or ax
        acc = np.array([r["test_acc"] for r in rows])
        solved = np.array([r["solved"] for r in rows])
        ax.hist(acc[solved], bins=bins, color="#2b6cb0", label="solved")
        ax.hist(acc[~solved], bins=bins, color="#c0392b", label="not solved")
        ax.set_title(f"k = {k}: {solved.mean():.0%} solved", fontsize=10)
        ax.set_xlabel("test accuracy")
        if i == 0:
            ax.set_ylabel("number of seeds")
            ax.legend(fontsize=8, loc="upper left")
        ax.grid(alpha=0.3)

    ax = fig.add_subplot(gs[1, :])
    ks = list(stats)
    p = np.array([stats[k][0] for k in ks])
    lo = np.array([stats[k][1] for k in ks])
    hi = np.array([stats[k][2] for k in ks])
    ax.errorbar(range(len(ks)), p, yerr=[p - lo, hi - p], fmt="o-", capsize=4,
                color="#2b6cb0")
    ax.set_xticks(range(len(ks)))
    ax.set_xticklabels([str(k) for k in ks])
    ax.set_xlabel("hidden units k")
    ax.set_ylabel("fraction of seeds that solve XOR")
    ax.set_ylim(-0.03, 1.05)
    ax.set_title("Success rate vs width (95% Wilson interval)", fontsize=10)
    ax.grid(alpha=0.3)
    fig.suptitle(f"Same data, same settings, {args.seeds} different random "
                 f"initializations", fontsize=11)
    fig.tight_layout()
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    fig.savefig(args.out, dpi=200)
    print(f"saved {args.out}")

    # Figure 2: decision boundaries for a failed and a successful init
    k_small = min(args.widths)
    rows = by_width[k_small]
    failed = next((r for r in rows if not r["solved"]), None)
    worked = next((r for r in rows if r["solved"]), None)
    splits = make_xor_splits(seed=0)
    Xtr, ytr = splits["train"]
    Xte, yte = splits["test"]
    lr_params, _ = train(baseline.init_params(), Xtr, ytr, args.lr, args.steps,
                         loss_and_grad=baseline.loss_and_grad,
                         accuracy_fn=baseline.accuracy)

    panels = [("Logistic regression (line)", lambda G: baseline.predict(lr_params, G),
               baseline.accuracy(lr_params, Xte, yte))]
    for label, row in (("failed", failed), ("solved", worked)):
        if row is None:
            continue
        res = run_one(row["k"], row["scale"], row["lr"], row["steps"], row["seed"],
                      return_params=True)
        panels.append((f"k = {row['k']}, seed {row['seed']} ({label})",
                       lambda G, p=res["params"]: predict(p, G), res["test_acc"]))

    fig, axes = plt.subplots(1, len(panels), figsize=(4.2 * len(panels), 4.2))
    for ax, (title, fn, acc) in zip(np.atleast_1d(axes), panels):
        draw_boundary(ax, fn, Xte, yte, f"{title}\ntest accuracy {acc:.2f}")
    fig.tight_layout()
    fig.savefig(args.out_boundaries, dpi=200)
    print(f"saved {args.out_boundaries}")

def plot_compare(args, by_init, stats_by_init):
    # Overlaid accuracy histograms per width, then success rate vs width
    colors = {"random": "#2b6cb0", "identical": "#c0392b"}
    all_acc = [r["test_acc"] for by_width in by_init.values()
               for rows in by_width.values() for r in rows]
    low = 0.70 if min(all_acc) >= 0.70 else 0.40
    bins = np.arange(low, 1.0075, 0.01)

    fig = plt.figure(figsize=(12, 6.8))
    gs = fig.add_gridspec(2, len(args.widths))
    first = None
    for i, k in enumerate(args.widths):
        ax = fig.add_subplot(gs[0, i], sharey=first)
        first = first or ax
        parts = []
        for init in ("random", "identical"):
            rows = by_init[init][k]
            acc = np.array([r["test_acc"] for r in rows])
            ax.hist(acc, bins=bins, color=colors[init], alpha=0.6, label=init)
            parts.append(f"{np.mean([r['solved'] for r in rows]):.0%}")
        ax.set_title(f"k = {k}: solved {parts[0]} random, {parts[1]} identical",
                     fontsize=9)
        ax.set_xlabel("test accuracy")
        if i == 0:
            ax.set_ylabel("number of seeds")
            ax.legend(fontsize=8, loc="upper left")
        ax.grid(alpha=0.3)

    ax = fig.add_subplot(gs[1, :])
    ks = args.widths
    for j, init in enumerate(("random", "identical")):
        st = stats_by_init[init]
        p = np.array([st[k][0] for k in ks])
        lo = np.array([st[k][1] for k in ks])
        hi = np.array([st[k][2] for k in ks])
        x = np.arange(len(ks)) + (j - 0.5) * 0.06
        ax.errorbar(x, p, yerr=[p - lo, hi - p], fmt="o-", capsize=4,
                    color=colors[init], label=init)
    ax.set_xticks(range(len(ks)))
    ax.set_xticklabels([str(k) for k in ks])
    ax.set_xlabel("hidden units k")
    ax.set_ylabel("fraction of seeds that solve XOR")
    ax.set_ylim(-0.03, 1.05)
    ax.set_title("Success rate vs width (95% Wilson interval)", fontsize=10)
    ax.legend(fontsize=8, loc="center right")
    ax.grid(alpha=0.3)
    fig.suptitle(f"Same data, same settings, {args.seeds} seeds: identical vs "
                 f"random initialization", fontsize=11)
    fig.tight_layout()
    os.makedirs(os.path.dirname(args.out_compare), exist_ok=True)
    fig.savefig(args.out_compare, dpi=200)
    print(f"saved {args.out_compare}")

if __name__ == "__main__":
    main()