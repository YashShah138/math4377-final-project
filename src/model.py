"""One-hidden-layer network: tanh hidden units, sigmoid output, cross-entropy loss.

Shapes (n = batch size, k = hidden units):
    X  : (n, 2)      inputs
    W1 : (k, 2)      first-layer weights
    b1 : (k,)        first-layer biases
    w2 : (k,)        output weights
    b2 : float       output bias
    a  : (n, k)      pre-activations     a = X W1^T + b1
    h  : (n, k)      hidden activations  h = tanh(a)
    z  : (n,)        logits              z = h w2 + b2
    p  : (n,)        probabilities       p = sigmoid(z) = P(y = 1 | x)
""" 

import numpy as np

def init_params(k, rng, scale=0.5):
    #Random initialization: every weight drawn from N(0, scale^2)
    return {
        "W1": scale * rng.standard_normal((k, 2)),
        "b1": np.zeros(k),
        "w2": scale * rng.standard_normal(k),
        "b2": 0.0,
    }

def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -500.0, 500.0)))

def forward(params, X):
    # Forward pass
    # Returns p and a cache of intermediates for backprop
    a = X @ params["W1"].T + params["b1"]   # (n, k)
    h = np.tanh(a)                          # (n, k)
    z = h @ params["w2"] + params["b2"]     # (n,)
    p = sigmoid(z)                          # (n,)
    return p, {"X": X, "a": a, "h": h, "z": z, "p": p}

def loss(z, y):
    # Mean cross-entropy, computed from the logits z for numerical stability
    return np.mean(np.logaddexp(0.0, z) - y * z)

def predict(params, X):
    # Hard class predictions in {0, 1}
    p, _ = forward(params, X)
    return (p >= 0.5).astype(int)

def accuracy(params, X, y):
    return float(np.mean(predict(params, X) == y))