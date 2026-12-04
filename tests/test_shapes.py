import numpy as np

from src.data import make_xor_splits
from src.gradients import backward
from src.model import forward, init_params, loss


def _setup(k=5, seed=0):
    X, y = make_xor_splits(seed=seed)["train"]
    params = init_params(k, np.random.default_rng(seed))
    p, cache = forward(params, X)
    return X, y, params, p, cache


def test_forward_shapes():
    X, y, params, p, cache = _setup(k=5)
    n = len(y)
    assert cache["a"].shape == (n, 5)
    assert cache["h"].shape == (n, 5)
    assert cache["z"].shape == (n,)
    assert p.shape == (n,)
    assert np.all((p > 0) & (p < 1))


def test_gradient_shapes_match_parameters():
    X, y, params, p, cache = _setup(k=5)
    grads = backward(params, cache, y)
    assert set(grads) == set(params)
    for name in ("W1", "b1", "w2"):
        assert grads[name].shape == params[name].shape, name
    assert np.shape(grads["b2"]) == ()


def test_loss_matches_textbook_cross_entropy():
    X, y, params, p, cache = _setup()
    textbook = -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))
    assert np.isclose(loss(cache["z"], y), textbook)


def test_all_zero_init_only_output_bias_gets_gradient():
    # With every parameter 0: h = 0 and w2 = 0, so delta = 0 and
    # dL/dw2 = (p - y) h = 0
    # Only b2 receives a gradient
    X, y = make_xor_splits()["train"]
    k = 4
    params = {"W1": np.zeros((k, 2)), "b1": np.zeros(k), "w2": np.zeros(k), "b2": 0.0}
    p, cache = forward(params, X)
    grads = backward(params, cache, y)
    assert np.all(grads["W1"] == 0)
    assert np.all(grads["b1"] == 0)
    assert np.all(grads["w2"] == 0)
    # p = 0.5 everywhere and y is balanced, so even db2 is 0 on XOR
    assert np.isclose(grads["b2"], 0.0)