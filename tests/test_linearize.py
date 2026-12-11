"""Numerical checks of the results in report Sections 3.1 to 3.3."""

import numpy as np
from src.data import make_xor_splits
from src.inits import identical_init, near_symmetric_init, random_init
from src.linearize import deviations, instability_matrix
from src.model import forward
from src.train import network_loss_and_grad

def _train_set():
    return make_xor_splits(seed=0)["train"]

def _permute(params, perm):
    return {"W1": params["W1"][perm], "b1": params["b1"][perm],
            "w2": params["w2"][perm], "b2": params["b2"]}

def _step(params, X, y, lr):
    _, g = network_loss_and_grad(params, X, y)
    return {name: params[name] - lr * g[name] for name in params}

def test_loss_is_invariant_and_gradient_equivariant_under_permutations():
    X, y = _train_set()
    params = random_init(5, np.random.default_rng(1))
    perm = np.array([3, 0, 4, 1, 2])
    l, g = network_loss_and_grad(params, X, y)
    lp, gp = network_loss_and_grad(_permute(params, perm), X, y)
    assert np.isclose(l, lp, rtol=0, atol=1e-14)
    for name in ("W1", "b1", "w2"):
        assert np.allclose(gp[name], g[name][perm], atol=1e-15)
    assert np.isclose(gp["b2"], g["b2"], atol=1e-15)

def test_two_equal_units_stay_equal_while_others_differ():
    # Partial symmetry: units 0 and 1 start equal, the rest are random
    X, y = _train_set()
    params = random_init(4, np.random.default_rng(2))
    params["W1"][1] = params["W1"][0]
    params["w2"][1] = params["w2"][0]
    for _ in range(500):
        params = _step(params, X, y, 0.5)
    assert np.array_equal(params["W1"][0], params["W1"][1])
    assert params["w2"][0] == params["w2"][1]
    assert np.abs(params["W1"][0] - params["W1"][2]).max() > 1e-2

def test_symmetric_dynamics_equal_one_unit_dynamics_with_rescaled_steps():
    # k identical units under GD with step lr == one unit (r, c, u = k v) under
    # GD with step lr / k on (r, c), lr * k on u and lr on b2
    X, y = _train_set()
    k, lr = 5, 0.5
    big = identical_init(k, np.random.default_rng(4))
    one = {"W1": big["W1"][:1].copy(), "b1": big["b1"][:1].copy(),
           "w2": np.array([k * big["w2"][0]]), "b2": big["b2"]}
    rates = {"W1": lr / k, "b1": lr / k, "w2": lr * k, "b2": lr}
    for _ in range(300):
        big = _step(big, X, y, lr)
        _, g = network_loss_and_grad(one, X, y)
        one = {name: one[name] - rates[name] * g[name] for name in one}
    assert np.allclose(big["W1"][0], one["W1"][0], atol=1e-10)
    assert np.isclose(k * big["w2"][0], one["w2"][0], atol=1e-10)
    assert np.allclose(forward(big, X)[0], forward(one, X)[0], atol=1e-12)

def test_instability_matrix_matches_finite_differences():
    # M is the Hessian of eta(phi) = (1/n) sum_j (p_j - y_j) psi(phi; x_j)
    # in phi, with p held fixed at the symmetric network's predictions
    X, y = _train_set()
    params = identical_init(3, np.random.default_rng(5))
    params["b1"][:] = 0.2
    p, _ = forward(params, X)
    w = (p - y) / len(y)

    def eta(phi):
        return w @ (phi[3] * np.tanh(X @ phi[:2] + phi[2]))

    phi0 = np.r_[params["W1"][0], params["b1"][0], params["w2"][0]]
    h = 1e-4
    H = np.zeros((4, 4))
    for a in range(4):
        for b in range(4):
            ea, eb = np.eye(4)[a] * h, np.eye(4)[b] * h
            H[a, b] = (eta(phi0 + ea + eb) - eta(phi0 + ea - eb)
                       - eta(phi0 - ea + eb) + eta(phi0 - ea - eb)) / (4 * h * h)
    assert np.allclose(instability_matrix(params, X, y), H, atol=1e-7)

def test_linearized_deviations_track_a_small_perturbation():
    X, y, lr = *_train_set(), 0.5
    sym = identical_init(5, np.random.default_rng(0))
    near = near_symmetric_init(5, np.random.default_rng(0), eps=1e-8)
    D = deviations(near)
    for _ in range(3000):
        M = instability_matrix(sym, X, y)
        D = D - lr * D @ M.T
        sym = _step(sym, X, y, lr)
        near = _step(near, X, y, lr)
    actual = deviations(near)
    assert np.abs(actual).max() > 1e2 * 1e-8          # the deviation has grown
    assert np.allclose(actual, D, rtol=0, atol=1e-3 * np.abs(D).max())

def test_instability_matrix_is_indefinite_with_interlacing_bound():
    # M[v, v] = 0, so any nonzero b_j = M[j, v] forces a negative eigenvalue,
    # at most (M_jj - sqrt(M_jj^2 + 4 b_j^2)) / 2 for every j
    X, y = _train_set()
    for seed in range(5):
        params = identical_init(4, np.random.default_rng(seed))
        M = instability_matrix(params, X, y)
        assert M[3, 3] == 0.0
        lam = np.linalg.eigvalsh(M).min()
        bounds = [(M[j, j] - np.sqrt(M[j, j]**2 + 4 * M[j, 3]**2)) / 2 for j in range(3)]
        assert lam < 0
        assert lam <= min(bounds) + 1e-15
