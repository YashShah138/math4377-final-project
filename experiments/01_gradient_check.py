"""Experiment 01: finite-difference check of the analytic gradients.

Sweeps the step size eps and plots the relative error between the analytic
gradient and the central-difference gradient. Expected shape: a U-curve.

    large eps  -> truncation error, shrinks like eps^2
    small eps  -> round-off error, grows like (machine epsilon) / eps

Usage:  PYTHONPATH=. python experiments/01_gradient_check.py --seed 0
"""

import argparse
import os
import matplotlib
import matplotlib.pyplot as plt
import numpy as np

from src.data import make_xor_splits
from src.gradcheck import check_gradients
from src.model import init_params

matplotlib.use("Agg")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--k", type=int, default=5, help="hidden units")
    parser.add_argument("--out", default="results/figures/gradcheck.png")
    args = parser.parse_args()

    X, y = make_xor_splits(seed=args.seed)["train"]
    params = init_params(args.k, np.random.default_rng(args.seed))

    eps_grid = np.logspace(-12, 0, 25)
    names = list(params)
    per_param = {n: [] for n in names}
    overall = []
    for eps in eps_grid:
        errors, total = check_gradients(params, X, y, eps=eps)
        overall.append(total)
        for n in names:
            per_param[n].append(errors[n])

    best = int(np.argmin(overall))
    print(f"k={args.k}, seed={args.seed}")
    print(f"best eps = {eps_grid[best]:.1e}, overall relative error = {overall[best]:.2e}")
    errors, total = check_gradients(params, X, y, eps=1e-5)
    print("at eps = 1e-5:")
    for n in names:
        print(f"  {n:>2}: {errors[n]:.2e}")
    print(f"  all: {total:.2e}")

    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    for n in names:
        ax.loglog(eps_grid, np.maximum(per_param[n], 1e-17), marker="o", ms=3,
                  lw=1, alpha=0.7, label=n)
    ax.loglog(eps_grid, np.maximum(overall, 1e-17), "k-", lw=2, label="all parameters")
    ref = overall[int(np.argmin(np.abs(eps_grid - 1e-2)))] * (eps_grid / 1e-2) ** 2
    ax.loglog(eps_grid, ref, "k--", lw=1, label=r"slope 2 ($\epsilon^2$)")
    ax.set_xlabel(r"step size $\epsilon$")
    ax.set_ylabel("relative error")
    ax.set_title("Gradient check: analytic vs central difference")
    ax.set_ylim(1e-12, 1e1)
    ax.legend(fontsize=8, ncol=2)
    ax.grid(True, which="both", alpha=0.3)
    fig.tight_layout()

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    fig.savefig(args.out, dpi=200)
    print(f"saved {args.out}")

if __name__ == "__main__":
    main()