"""Experiment 06: linearized symmetry breaking.

Checks the linear theory of report Section 3.3 against the near-symmetric runs
of experiment 03 (k = 5, seed 0, lr 0.5).

Along the symmetric trajectory (identical init) we compute the instability
matrix M_t and propagate a deviation through d <- (I - lr M_t) d. Because the
recursion is linear, one propagation from the eps = 1 noise direction gives an
amplification curve A(t), and the predicted gap for any eps is eps * A(t).
The predicted escape step is the first t with eps * A(t) >= 1.

Writes  results/figures/linearization.png
Usage:  PYTHONPATH=. python experiments/06_linearization.py
"""

import argparse
import os
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from src.data import make_xor_splits
from src.inits import identical_init, near_symmetric_init, symmetry_gap
from src.linearize import deviations, instability_matrix
from src.train import network_loss_and_grad, train
matplotlib.use("Agg")

ESCAPE_LOSS = 0.3

def gap_of(D):
    # symmetry gap of a deviation array (largest difference from unit 0)
    return float(np.abs(D - D[0]).max())

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--lr", type=float, default=0.5)
    parser.add_argument("--steps", type=int, default=20000)
    parser.add_argument("--out", default="results/figures/linearization.png")
    args = parser.parse_args()

    X, y = make_xor_splits(seed=args.seed)["train"]

    def rng():
        return np.random.default_rng(args.seed)

    # Symmetric trajectory, its loss, lambda_min(M_t), and the amplification
    # A(t) of the eps = 1 deviation direction under the linear recursion
    sym = identical_init(args.k, rng())
    D = deviations(near_symmetric_init(args.k, rng(), eps=1.0))
    T = args.steps
    loss, lam_min, A = np.zeros(T + 1), np.zeros(T + 1), np.zeros(T + 1)
    for t in range(T + 1):
        loss[t], grads = network_loss_and_grad(sym, X, y)
        M = instability_matrix(sym, X, y)
        lam_min[t] = np.linalg.eigvalsh(M).min()
        A[t] = gap_of(D)
        D = D - args.lr * D @ M.T
        for name in sym:
            sym[name] = sym[name] - args.lr * grads[name]

    # Actual runs: identical (rounding only) and two near-symmetric starts
    metrics = {"gap": symmetry_gap}
    _, h_id = train(identical_init(args.k, rng()), X, y, args.lr, T, metrics=metrics)
    gaps = {"identical (rounding only)": h_id["gap"]}
    for eps in (1e-3, 1e-8):
        _, h = train(near_symmetric_init(args.k, rng(), eps=eps), X, y, args.lr, T,
                     metrics=metrics)
        gaps[f"eps = {eps:.0e}"] = h["gap"]

    # Escape steps: observed (loss < 0.3) and predicted (eps * A(t) >= 1)
    eps_grid = np.logspace(-12, -1, 12)
    observed, predicted = [], []
    for eps in eps_grid:
        _, h = train(near_symmetric_init(args.k, rng(), eps=eps), X, y, args.lr, T)
        below = np.flatnonzero(h["train_loss"] < ESCAPE_LOSS)
        observed.append(int(below[0]) if below.size else None)
        hit = np.flatnonzero(eps * A >= 1.0)
        predicted.append(int(hit[0]) if hit.size else None)

    leave = int(np.flatnonzero(loss < 0.6)[0])
    print(f"seed={args.seed}, k={args.k}, lr={args.lr}, steps={T}")
    print(f"symmetric run: loss {loss[0]:.4f} -> {loss[-1]:.4f}, "
          f"first below 0.6 at step {leave}")
    print(f"lambda_min(M_t): max {lam_min.max():.2e}, min {lam_min.min():.2e} "
          f"at step {lam_min.argmin()}; negative at every step: {bool((lam_min < 0).all())}")
    print(f"log10 amplification A(t): t=2000 {np.log10(A[2000]):.1f}, "
          f"t=5000 {np.log10(A[5000]):.1f}, t=10000 {np.log10(A[10000]):.1f}, "
          f"t={T} {np.log10(A[T]):.1f}")
    g_id = gaps["identical (rounding only)"][-1]
    print(f"identical run: final gap {g_id:.2e}, implied initial perturbation "
          f"{g_id / A[T]:.1e}")
    print(f"{'eps':>8}{'observed':>10}{'predicted':>11}")
    for eps, o, p in zip(eps_grid, observed, predicted):
        print(f"{eps:8.0e}{str(o):>10}{str(p):>11}")

    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    ax = axes[0]
    ax.plot(loss, color="#c0392b")
    ax.set_xlabel("gradient descent step")
    ax.set_ylabel("training loss (symmetric run)", color="#c0392b")
    ax.axhline(np.log(2), color="grey", ls=":", lw=1)
    ax2 = ax.twinx()
    ax2.plot(-lam_min, color="#2b6cb0")
    ax2.set_yscale("log")
    ax2.set_ylabel(r"$-\lambda_{\min}(M_t)$", color="#2b6cb0")
    ax.set_title("A. Symmetric trajectory and its instability", fontsize=10)
    ax.grid(alpha=0.3)

    ax = axes[1]
    colors = ["#c0392b", "#e69f00", "#7b4fa6"]
    scales = [g_id / A[T], 1e-3, 1e-8]
    for (name, g), c, s in zip(gaps.items(), colors, scales):
        ax.plot(np.maximum(g, 1e-18), color=c, label=f"{name}: actual")
        ax.plot(s * A, color=c, ls="--", lw=1)
    ax.plot([], [], color="k", ls="--", lw=1, label=r"linear theory $\varepsilon A(t)$")
    ax.set_yscale("log")
    ax.set_ylim(1e-18, 1e2)
    ax.set_xlabel("gradient descent step")
    ax.set_ylabel(r"symmetry gap $\Gamma$")
    ax.set_title("B. Gap: actual vs linear prediction", fontsize=10)
    ax.legend(fontsize=7, loc="lower right")
    ax.grid(alpha=0.3)

    ax = axes[2]
    ok = [i for i, o in enumerate(observed) if o is not None]
    ax.plot(eps_grid[ok], [observed[i] for i in ok], "o-", color="#c0392b",
            label="observed (loss < 0.3)")
    okp = [i for i, p in enumerate(predicted) if p is not None]
    ax.plot(eps_grid[okp], [predicted[i] for i in okp], "s--", color="#2b6cb0",
            label=r"predicted ($\varepsilon A(t) = 1$)")
    ax.set_xscale("log")
    ax.set_xlabel(r"perturbation size $\varepsilon$")
    ax.set_ylabel("steps to escape")
    ax.set_title("C. Escape time vs perturbation size", fontsize=10)
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    fig.tight_layout()
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    fig.savefig(args.out, dpi=200)
    print(f"saved {args.out}")

if __name__ == "__main__":
    main()
