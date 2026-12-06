"""Experiment 02: one-hidden-layer network vs logistic regression on noisy XOR.

Both models use the same data, the same learning rate, the same number of
full-batch gradient descent steps, and the same training loop. The only
difference is the model: a linear boundary versus a hidden layer.

Hyperparameters (k = 5, lr = 0.5, 5000 steps) were chosen by looking at
validation accuracy only. The test set is used once, for the final numbers.

Usage:  PYTHONPATH=. python experiments/02_baseline.py --seed 0
"""

import argparse
import os
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from src import baseline
from src.data import make_xor_splits
from src.model import accuracy, init_params, predict
from src.train import train
matplotlib.use("Agg")

def boundary_grid(predict_fn, lo=-0.7, hi=1.7, n=300):
    xs = np.linspace(lo, hi, n)
    xx, yy = np.meshgrid(xs, xs)
    grid = np.column_stack([xx.ravel(), yy.ravel()])
    return xx, yy, predict_fn(grid).reshape(xx.shape)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--lr", type=float, default=0.5)
    parser.add_argument("--steps", type=int, default=5000)
    parser.add_argument("--out", default="results/figures/baseline.png")
    args = parser.parse_args()

    splits = make_xor_splits(seed=args.seed)
    (Xtr, ytr), (Xv, yv), (Xte, yte) = splits["train"], splits["val"], splits["test"]

    net_params, net_hist = train(
        init_params(args.k, np.random.default_rng(args.seed)),
        Xtr, ytr, args.lr, args.steps, X_val=Xv, y_val=yv,
    )
    lr_params, lr_hist = train(
        baseline.init_params(), Xtr, ytr, args.lr, args.steps,
        loss_and_grad=baseline.loss_and_grad, accuracy_fn=baseline.accuracy,
        X_val=Xv, y_val=yv,
    )

    print(f"seed={args.seed}, k={args.k}, lr={args.lr}, steps={args.steps}")
    print(f"{'':22}{'train':>8}{'val':>8}{'test':>8}")
    print(f"{'network accuracy':22}"
          f"{accuracy(net_params, Xtr, ytr):8.3f}"
          f"{accuracy(net_params, Xv, yv):8.3f}"
          f"{accuracy(net_params, Xte, yte):8.3f}")
    print(f"{'logistic regression':22}"
          f"{baseline.accuracy(lr_params, Xtr, ytr):8.3f}"
          f"{baseline.accuracy(lr_params, Xv, yv):8.3f}"
          f"{baseline.accuracy(lr_params, Xte, yte):8.3f}")
    print(f"final train loss: network {net_hist['train_loss'][-1]:.4f}, "
          f"logistic {lr_hist['train_loss'][-1]:.4f} (ln 2 = {np.log(2):.4f})")

    fig, axes = plt.subplots(1, 3, figsize=(13, 4))

    ax = axes[0]
    ax.plot(net_hist["train_loss"], label="network (train)")
    ax.plot(net_hist["val_loss"], "--", label="network (val)")
    ax.plot(lr_hist["train_loss"], label="logistic (train)")
    ax.plot(lr_hist["val_loss"], "--", label="logistic (val)")
    ax.axhline(np.log(2), color="gray", lw=0.8, ls=":")
    ax.text(args.steps * 0.5, np.log(2) + 0.01, "ln 2 (guessing 50/50)",
            color="gray", fontsize=8)
    ax.set_xlabel("gradient descent step")
    ax.set_ylabel("cross-entropy loss")
    ax.set_title("Loss curves")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    for ax, title, fn, acc in (
        (axes[1], "Logistic regression", lambda G: baseline.predict(lr_params, G),
         baseline.accuracy(lr_params, Xte, yte)),
        (axes[2], f"Network (k = {args.k})", lambda G: predict(net_params, G),
         accuracy(net_params, Xte, yte)),
    ):
        xx, yy, zz = boundary_grid(fn)
        ax.contourf(xx, yy, zz, levels=[-0.5, 0.5, 1.5],
                    colors=["#cfe0f3", "#f6d5c8"], alpha=0.9)
        ax.scatter(*Xte[yte == 0].T, s=12, c="#2b6cb0", label="class 0")
        ax.scatter(*Xte[yte == 1].T, s=12, c="#c0502d", label="class 1")
        ax.set_title(f"{title}: test accuracy {acc:.2f}")
        ax.set_xlabel("$x_1$")
        ax.set_ylabel("$x_2$")
        ax.set_aspect("equal")
    axes[1].legend(fontsize=8, loc="upper right")
    fig.tight_layout()

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    fig.savefig(args.out, dpi=200)
    print(f"saved {args.out}")

if __name__ == "__main__":
    main()