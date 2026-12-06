import numpy as np
import pytest

from src.data import make_xor_splits
from src.gradcheck import check_gradients
from src.gradients import backward
from src.model import forward, init_params

def _problem(k, seed):
    X, y = make_xor_splits(seed=seed)["train"]
    params = init_params(k, np.random.default_rng(seed))
    return params, X, y

@pytest.mark.parametrize("k", [1, 2, 5, 20])
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_analytic_gradients_match_finite_differences(k, seed):
    params, X, y = _problem(k, seed)
    errors, overall = check_gradients(params, X, y, eps=1e-5)
    assert overall < 1e-7
    for name, err in errors.items():
        assert err < 1e-6, f"{name}: relative error {err}"

def test_check_detects_a_wrong_gradient():
    # A gradient check that cannot fail proves nothing, so break one on purpose.
    params, X, y = _problem(k=5, seed=0)
    _, cache = forward(params, X)
    wrong = backward(params, cache, y)
    wrong["W1"] = 1.1 * wrong["W1"]
    errors, overall = check_gradients(params, X, y, analytic=wrong)
    assert errors["W1"] > 1e-2
    assert errors["w2"] < 1e-6

def test_check_detects_a_missing_tanh_derivative():
    # The classic backprop bug: forget the (1 - h^2) factor.
    params, X, y = _problem(k=5, seed=0)
    _, cache = forward(params, X)
    n = len(y)
    dz = (cache["p"] - y) / n
    delta_wrong = np.outer(dz, params["w2"])
    wrong = backward(params, cache, y)
    wrong["W1"] = delta_wrong.T @ X
    wrong["b1"] = delta_wrong.sum(axis=0)
    _, overall = check_gradients(params, X, y, analytic=wrong)
    assert overall > 1e-2
