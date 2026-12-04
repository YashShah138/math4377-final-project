"""Analytic gradients of the mean cross-entropy loss (backpropagation)

Each line below is one step of the chain rule from the README, Section 2.
The loss is the mean over n examples, so every per-example gradient carries
a factor 1/n.
"""

import numpy as np


def backward(params, cache, y):
    # Return a dict of gradients with the same keys and shapes as `params`
    X, h, p = cache["X"], cache["h"], cache["p"]
    n = len(y)

    # Loss -> logit:  dL/dz = p - y (the sigmoid and cross-entropy cancel)
    dz = (p - y) / n  # (n,)

    # Output layer:  dL/dw2 = (p - y) h,  dL/db2 = p - y
    dw2 = h.T @ dz    # (k,)
    db2 = dz.sum()    # scalar

    # Back through the hidden layer:  dL/dh = (p - y) w2
    dh = np.outer(dz, params["w2"])    # (n, k)

    # Through tanh:  delta = dL/da = dL/dh * (1 - h^2)
    delta = dh * (1.0 - h**2)    # (n, k)

    # First layer:  dL/dW1 = delta x^T (summed over examples),  dL/db1 = delta
    dW1 = delta.T @ X            # (k, 2)
    db1 = delta.sum(axis=0)      # (k,)

    return {"W1": dW1, "b1": db1, "w2": dw2, "b2": db2}