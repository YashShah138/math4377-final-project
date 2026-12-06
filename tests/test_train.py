import numpy as np
from src import baseline
from src.data import make_xor_splits
from src.model import accuracy, init_params
from src.train import train

def _data(seed=0):
    s = make_xor_splits(seed=seed)
    return s["train"], s["val"]

def test_train_does_not_modify_the_input_parameters():
    (X, y), _ = _data()
    params = init_params(5, np.random.default_rng(0))
    before = {k: np.array(v, copy=True) for k, v in params.items()}
    train(params, X, y, lr=0.5, steps=20)
    for k in params:
        assert np.array_equal(params[k], before[k])

def test_history_has_one_entry_per_step_plus_the_start():
    (X, y), (Xv, yv) = _data()
    _, hist = train(
        init_params(
            3, 
            np.random.default_rng(0)), 
        X, y, 0.1, 50, X_val=Xv, y_val=yv)
    
    for key in ("train_loss", "train_acc", "val_loss", "val_acc"):
        assert hist[key].shape == (51,)

def test_training_loss_decreases_for_a_small_learning_rate():
    (X, y), _ = _data()
    _, hist = train(
        init_params(
            5, 
            np.random.default_rng(0)), 
        X, y, lr=0.1, steps=500)
    
    assert np.all(np.diff(hist["train_loss"]) <= 1e-12)
    assert hist["train_loss"][-1] < 0.5 * hist["train_loss"][0]

def test_network_solves_xor():
    (X, y), (Xv, yv) = _data()
    params, _ = train(
        init_params(
            5, 
            np.random.default_rng(0)), 
        X, y, 0.5, 5000)
    
    assert accuracy(params, Xv, yv) > 0.95

def test_logistic_regression_cannot_solve_xor():
    # Linear boundary + XOR: expect roughly chance
    (X, y), (Xv, yv) = _data()
    params, hist = train(
        baseline.init_params(), X, y, 0.5, 5000,
        loss_and_grad=baseline.loss_and_grad, accuracy_fn=baseline.accuracy,
    )
    assert baseline.accuracy(params, Xv, yv) < 0.65
    assert hist["train_loss"][-1] > 0.65    # stuck near ln 2 = 0.693

def test_logistic_gradient_matches_finite_differences():
    (X, y), _ = _data()
    params = {"w": np.array([0.3, -0.7]), "b": 0.1}
    _, grads = baseline.loss_and_grad(params, X, y)
    eps = 1e-6
    for name in ("w", "b"):
        base = np.array(params[name], dtype=float)
        for idx in np.ndindex(base.shape):
            plus, minus = dict(params), dict(params)
            up, down = base.copy(), base.copy()
            up[idx] += eps
            down[idx] -= eps
            plus[name], minus[name] = up, down
            num = (baseline.loss_and_grad(plus, X, y)[0]
                   - baseline.loss_and_grad(minus, X, y)[0]) / (2 * eps)
            assert np.isclose(np.asarray(grads[name])[idx], num, rtol=1e-6, atol=1e-9)