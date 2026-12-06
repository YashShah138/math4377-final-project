"""Finite-difference gradient checking.

The central difference approximates each partial derivative as

    dL/d theta_i  ~  [ L(theta + eps e_i) - L(theta - eps e_i) ] / (2 eps).

Its truncation error is O(eps^2), so it should agree with the analytic
gradient to many digits when eps is moderate. If eps is too small,
floating-point round-off dominates instead.
"""

import numpy as np

from src.gradients import backward
from src.model import forward, loss

def loss_at(params, X, y):
    # Mean cross-entropy of the network with the given parameters
    _, cache = forward(params, X)
    return loss(cache["z"], y)

def numerical_gradient(params, X, y, eps=1e-5):
    # Central-difference gradient
    # Returns a dict with the shapes of `params`
    
    grads = {}
    for name, value in params.items():
        base = np.array(value, dtype=float)
        g = np.zeros_like(base)
        for idx in np.ndindex(base.shape):
            shifted = dict(params)

            plus = base.copy()
            plus[idx] += eps
            shifted[name] = plus
            loss_plus = loss_at(shifted, X, y)

            minus = base.copy()
            minus[idx] -= eps
            shifted[name] = minus
            loss_minus = loss_at(shifted, X, y)

            g[idx] = (loss_plus - loss_minus) / (2.0 * eps)
        grads[name] = g
    return grads

def relative_error(a, b):
    """||a - b|| / (||a|| + ||b||), with 0 when both are exactly zero."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    denom = np.linalg.norm(a) + np.linalg.norm(b)
    return 0.0 if denom == 0.0 else float(np.linalg.norm(a - b) / denom)

def check_gradients(params, X, y, eps=1e-5, analytic=None):
    """Compare analytic and numerical gradients.

    Returns (errors, overall): `errors` maps each parameter name to its
    relative error, and `overall` is the relative error of all gradients
    stacked into one vector. `analytic` can be supplied to test a
    different set of gradients than `backward` produces.
    """
    if analytic is None:
        _, cache = forward(params, X)
        analytic = backward(params, cache, y)
    numeric = numerical_gradient(params, X, y, eps)

    errors = {name: relative_error(analytic[name], numeric[name]) for name in params}
    a_all = np.concatenate([np.ravel(analytic[n]) for n in params])
    n_all = np.concatenate([np.ravel(numeric[n]) for n in params])
    return errors, relative_error(a_all, n_all)
