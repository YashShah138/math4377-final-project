"""Deterministic full-batch gradient descent.

Update rule, applied to every parameter at every step:

    theta  <-  theta - lr * grad L(theta)

where L is the mean cross-entropy over the whole training set. There is no
shuffling, no minibatching, and no noise, so the only randomness in a run is
the initial parameters. That is what lets the symmetry proof in the README
apply exactly.
"""

import numpy as np
from src.gradients import backward
from src.model import accuracy, forward, loss

def network_loss_and_grad(params, X, y):
    # Loss and analytic gradients for the one-hidden-layer network
    _, cache = forward(params, X)
    return loss(cache["z"], y), backward(params, cache, y)

def network_accuracy(params, X, y):
    return accuracy(params, X, y)

def train(
    params,
    X,
    y,
    lr,
    steps,
    loss_and_grad=network_loss_and_grad,
    accuracy_fn=network_accuracy,
    X_val=None,
    y_val=None,
    metrics=None,
):
    # Run full-batch gradient descent and return (final_params, history)
    params = {k: np.array(v, dtype=float) for k, v in params.items()}
    has_val = X_val is not None
    history = {"train_loss": [], "train_acc": []}
    if has_val:
        history.update(val_loss=[], val_acc=[])
    metrics = metrics or {}
    for name in metrics:
        history[name] = []

    def record():
        for name, fn in metrics.items():
            history[name].append(fn(params))
        l, _ = loss_and_grad(params, X, y)
        history["train_loss"].append(l)
        history["train_acc"].append(accuracy_fn(params, X, y))
        if has_val:
            vl, _ = loss_and_grad(params, X_val, y_val)
            history["val_loss"].append(vl)
            history["val_acc"].append(accuracy_fn(params, X_val, y_val))

    record()
    for _ in range(steps):
        _, grads = loss_and_grad(params, X, y)
        for name in params:
            params[name] = params[name] - lr * grads[name]
        record()

    return params, {k: np.array(v) for k, v in history.items()}