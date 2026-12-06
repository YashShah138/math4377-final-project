"""Logistic regression baseline: z = w . x + b, p = sigmoid(z).

This is the network with the hidden layer removed. Its loss is convex in
(w, b), and its decision boundary {x : w . x + b = 0} is a straight line.
It is trained with the same gradient descent loop as the network
(src/train.py).

Gradients (mean cross-entropy over n examples):

    dL/dz = (p - y) / n
    dL/dw = X^T dL/dz        shape (2,)
    dL/db = sum dL/dz        scalar
"""

import numpy as np
from src.model import loss, sigmoid

def init_params():
    # Zero start. The loss is convex, so the start does not matter.
    return {"w": np.zeros(2), "b": 0.0}

def forward(params, X):
    z = X @ params["w"] + params["b"]
    return sigmoid(z), z

def loss_and_grad(params, X, y):
    p, z = forward(params, X)
    dz = (p - y) / len(y)
    return loss(z, y), {"w": X.T @ dz, "b": dz.sum()}

def predict(params, X):
    p, _ = forward(params, X)
    return (p >= 0.5).astype(int)

def accuracy(params, X, y):
    return float(np.mean(predict(params, X) == y))