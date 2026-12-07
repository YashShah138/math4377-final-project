"""Experiment 03: identical vs random vs near-symmetric initialization.

Tests the symmetry result from the README (Section 3):

  * identical init  -> hidden units stay identical, so the network acts like
                       one hidden unit and cannot solve XOR;
  * random init     -> units separate and the network solves XOR;
  * near-symmetric  -> units separate slowly: the smaller the perturbation
                       eps, the longer the plateau before the loss drops.

Panels: (A) training loss, (B) decision boundary of the identical-init
network, (C) symmetry gap between hidden units over training, (D) number of
steps to escape the plateau as a function of eps.

Usage:  PYTHONPATH=. python experiments/03_symmetry.py --seed 0
"""

import argparse
import os
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from src.data import make_xor_splits
from src.inits import identical_init, near_symmetric_init, random_init, symmetry_gap
from src.model import accuracy, predict
from src.train import train
matplotlib.use("Agg")

ESCAPE_LOSS = 0.3   # below this the network has left the plateau

def escape_step(train_loss):
    # First step at which the training loss drops below ESCAPE_LOSS, or None
    below = np.flatnonzero(train_loss < ESCAPE_LOSS)
    return int(below[0]) if below.size else None

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--lr", type=float, default=0.5)
    parser.add_argument("--steps", type=int, default=20000)
    parser.add_argument("--out", default="results/figures/symmetry.png")
    args = parser.parse_args()

    s = make_xor_splits(seed=args.seed)
    (Xtr, ytr), (Xv, yv), (Xte, yte) = s["train"], s["val"], s["test"]
    metrics = {"gap": symmetry_gap}

    def run(params):
        return train(params, Xtr, ytr, args.lr, args.steps,
                     X_val=Xv, y_val=yv, metrics=metrics)

    def rng():
        return np.random.default_rng(args.seed)

    runs = {
        "identical": run(identical_init(args.k, rng())),
        "random": run(random_init(args.k, rng())),
        "near-symmetric, eps=1e-3": run(near_symmetric_init(args.k, rng(), eps=1e-3)),
        "near-symmetric, eps=1e-8": run(near_symmetric_init(args.k, rng(), eps=1e-8)),
    }

    print(f"seed={args.seed}, k={args.k}, lr={args.lr}, steps={args.steps}")
    print(f"{'init':26}{'train loss':>11}{'val acc':>9}{'test acc':>9}"
          f"{'final gap':>11}{'escape':>8}")
    for name, (p, h) in runs.items():
        esc = escape_step(h["train_loss"])
        print(f"{name:26}{h['train_loss'][-1]:11.4f}"
              f"{accuracy(p, Xv, yv):9.3f}{accuracy(p, Xte, yte):9.3f}"
              f"{h['gap'][-1]:11.1e}{str(esc):>8}")
    print(
        f"max gap during identical-init run: {runs['identical'][1]['gap'].max():.1e}"
    )

    # Escape time as a function of eps
    eps_grid = np.logspace(-12, -1, 12)
    escapes = []
    for eps in eps_grid:
        _, h = train(near_symmetric_init(args.k, rng(), eps=eps), Xtr, ytr,
                     args.lr, args.steps)
        escapes.append(escape_step(h["train_loss"]))
    print("eps -> escape step:")
    for eps, e in zip(eps_grid, escapes):
        print(f"  {eps:8.0e}  {e}")

    colors = {"identical": "#c0392b", "random": "#2b6cb0",
              "near-symmetric, eps=1e-3": "#e69f00",
              "near-symmetric, eps=1e-8": "#7b4fa6"}
    fig, axes = plt.subplots(2, 2, figsize=(11, 8))

    ax = axes[0, 0]
    for name, (_, h) in runs.items():
        ax.plot(h["train_loss"], color=colors[name], label=name)
    ax.set_xscale("symlog", linthresh=100)
    ax.set_xlim(0, args.steps)
    ax.set_xlabel("gradient descent step")
    ax.set_ylabel("training loss")
    ax.set_title("A. Training loss")
    ax.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2)
    ax.grid(alpha=0.3)

    ax = axes[0, 1]
    p_id = runs["identical"][0]
    xs = np.linspace(-0.7, 1.7, 300)
    xx, yy = np.meshgrid(xs, xs)
    zz = predict(p_id, np.column_stack([xx.ravel(), yy.ravel()])).reshape(xx.shape)
    ax.contourf(xx, yy, zz, levels=[-0.5, 0.5, 1.5], colors=["#cfe0f3", "#f6d5c8"])
    ax.scatter(*Xte[yte == 0].T, s=10, c="#2b6cb0")
    ax.scatter(*Xte[yte == 1].T, s=10, c="#c0502d")
    ax.set_aspect("equal")
    ax.set_xlabel("$x_1$")
    ax.set_ylabel("$x_2$")
    ax.set_title(f"B. Identical init, test accuracy {accuracy(p_id, Xte, yte):.2f}")

    ax = axes[1, 0]
    for name, (_, h) in runs.items():
        ax.plot(np.maximum(h["gap"], 1e-17), color=colors[name], label=name)
    ax.set_yscale("log")
    ax.set_xscale("symlog", linthresh=100)
    ax.set_xlim(0, args.steps)
    ax.set_ylim(1e-17, 1e1)
    ax.set_xlabel("gradient descent step")
    ax.set_ylabel("symmetry gap (max difference between units)")
    ax.set_title("C. Do the hidden units separate?")
    ax.grid(alpha=0.3, which="both")

    ax = axes[1, 1]
    pts = [(e, s_) for e, s_ in zip(eps_grid, escapes) if s_ is not None]
    ax.semilogx([p[0] for p in pts], [p[1] for p in pts], "o-", color="#7b4fa6")
    ax.set_xlabel(r"perturbation size $\epsilon$")
    ax.set_ylabel(f"steps until loss < {ESCAPE_LOSS}")
    ax.set_title("D. Smaller perturbation, longer plateau")
    ax.grid(alpha=0.3)

    fig.tight_layout()
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    fig.savefig(args.out, dpi=200)
    print(f"saved {args.out}")

if __name__ == "__main__":
    main()