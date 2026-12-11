"""Helpers for the initialization sweeps (Stage 5).

One "run" trains one network from one random initialization on one fixed
dataset with full-batch gradient descent. The data never changes between
runs, so any difference between runs comes from the initialization alone.

A run counts as *solved* when its final training loss is below SOLVED_LOSS.
This uses training loss only, never the test set. For reference, a network
stuck at "one effective hidden unit" sits at about 0.52 and a network that has
solved noisy XOR sits at about 0.01 to 0.05.
"""

import csv
import numpy as np
from concurrent.futures import ProcessPoolExecutor
from src.data import make_xor_splits
from src.inits import identical_init, random_init, symmetry_gap
from src.model import accuracy
from src.train import network_loss_and_grad

SOLVED_LOSS = 0.3

# Initializations a sweep can use. For "identical" the seed only changes the
# shared row r and shared output weight v that every hidden unit starts with.
INITS = {"random": random_init, "identical": identical_init}

def run_one(k, scale, lr, steps, seed, data_seed=0, return_params=False,
            init="random"):
    # Train one network from the initialization `init` drawn with `seed`
    splits = make_xor_splits(seed=data_seed)
    (X, y), (Xv, yv), (Xte, yte) = splits["train"], splits["val"], splits["test"]

    params = INITS[init](k, np.random.default_rng(seed), scale)
    steps_to_solve = None
    for t in range(steps):
        l, grads = network_loss_and_grad(params, X, y)
        if steps_to_solve is None and l < SOLVED_LOSS:
            steps_to_solve = t
        for name in params:
            params[name] = params[name] - lr * grads[name]
    final_loss, _ = network_loss_and_grad(params, X, y)

    result = {
        "init": init,
        "k": k,
        "scale": scale,
        "lr": lr,
        "steps": steps,
        "seed": seed,
        "final_train_loss": float(final_loss),
        "val_acc": accuracy(params, Xv, yv),
        "test_acc": accuracy(params, Xte, yte),
        "solved": bool(final_loss < SOLVED_LOSS),
        "steps_to_solve": steps_to_solve,
        "final_gap": symmetry_gap(params),
    }
    if return_params:
        result["params"] = params
    return result

def _run_config(config):
    return run_one(**config)

def run_many(configs, workers=1):
    # Run a list of run_one keyword dicts
    # Results keep the input order
    if workers <= 1:
        return [_run_config(c) for c in configs]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(_run_config, configs, chunksize=8))

def wilson_interval(successes, n, z=1.96):
    # 95% Wilson score interval for a proportion
    # Returns (low, high)
    if n == 0:
        return (0.0, 1.0)
    p = successes / n
    denom = 1.0 + z**2 / n
    center = (p + z**2 / (2 * n)) / denom
    half = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / denom
    # At p = 0 or p = 1 the bound equals p exactly; set it directly so rounding
    # cannot leave it a hair inside (e.g. 0.9999999999999999 for 100/100)
    lo = 0.0 if successes == 0 else max(0.0, center - half)
    hi = 1.0 if successes == n else min(1.0, center + half)
    return (lo, hi)

FIELDS = ["init", "k", "scale", "lr", "steps", "seed", "final_train_loss", "val_acc",
          "test_acc", "solved", "steps_to_solve", "final_gap"]

def write_csv(path, rows):
    # Write run results (without the "params" entry) to a CSV file
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: ("" if row[k] is None else row[k]) for k in FIELDS})