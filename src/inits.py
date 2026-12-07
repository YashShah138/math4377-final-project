"""Initializations for the one-hidden-layer network.

    random_init          every weight drawn independently from N(0, scale^2)
    identical_init       all hidden units start with the same parameters
    near_symmetric_init  identical, plus a tiny random perturbation of size eps

and `symmetry_gap`, which measures how far apart the hidden units are.
"""

import numpy as np
from src.model import init_params

def random_init(k, rng, scale=0.5):
    # Independent random weights, biases zero (the usual init)
    return init_params(k, rng, scale)

def identical_init(k, rng, scale=0.5):
    # All k hidden units share one weight vector r and one output weight v
    r = scale * rng.standard_normal(2)
    v = scale * rng.standard_normal()
    return {
        "W1": np.tile(r, (k, 1)),
        "b1": np.zeros(k),
        "w2": np.full(k, v),
        "b2": 0.0,
    }

def near_symmetric_init(k, rng, scale=0.5, eps=1e-3):
    # Identical init plus eps * (standard normal noise) on W1 and w2
    params = identical_init(k, rng, scale)
    params["W1"] = params["W1"] + eps * rng.standard_normal(params["W1"].shape)
    params["w2"] = params["w2"] + eps * rng.standard_normal(params["w2"].shape)
    return params

def symmetry_gap(params):
    # Largest difference between any hidden unit and hidden unit 0.
    # Zero means all hidden units have identical parameters.
    return float(
        max(
            np.abs(params["W1"] - params["W1"][0]).max(),
            np.abs(params["b1"] - params["b1"][0]).max(),
            np.abs(params["w2"] - params["w2"][0]).max(),
        )
    )