import numpy as np
import pytest
from src.data import make_xor_splits
from src.inits import identical_init, near_symmetric_init, random_init, symmetry_gap
from src.model import accuracy, forward
from src.train import train

def _data(seed=0):
    s = make_xor_splits(seed=seed)
    return s["train"], s["val"]

def test_symmetry_gap_is_zero_for_identical_init_and_positive_for_random():
    assert symmetry_gap(identical_init(5, np.random.default_rng(0))) == 0.0
    assert symmetry_gap(random_init(5, np.random.default_rng(0))) > 0.1

@pytest.mark.parametrize("k", [2, 3, 5, 8])
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_identical_units_stay_identical_under_full_batch_gd(k, seed):
    # The induction proof in the README, checked numerically. 
    # In exact arithmetic the gap is 0 forever; 
    # in floating point it stays at rounding level (~1e-16) for a long time, 
    # so we check a finite horizon.
    (X, y), _ = _data(seed)
    params, hist = train(identical_init(k, np.random.default_rng(seed)),
                         X, y, lr=0.5, steps=300, metrics={"gap": symmetry_gap})
    assert hist["gap"].max() < 1e-12
    assert symmetry_gap(params) < 1e-12

def test_k_identical_units_compute_the_same_function_as_one_unit():
    # k units with output weight v each == 1 unit with output weight k * v
    (X, y), _ = _data()
    k = 6
    big = identical_init(k, np.random.default_rng(3))
    small = {
        "W1": big["W1"][:1].copy(),
        "b1": big["b1"][:1].copy(),
        "w2": np.array([k * big["w2"][0]]),
        "b2": big["b2"],
    }
    p_big, _ = forward(big, X)
    p_small, _ = forward(small, X)
    assert np.allclose(p_big, p_small, atol=1e-12)

def test_identical_init_cannot_solve_xor():
    # One effective hidden unit gives a ridge function with a straight
    # decision boundary: at best 3 of the 4 corners
    (X, y), (Xv, yv) = _data()
    params, hist = train(identical_init(4, np.random.default_rng(0)),
                         X, y, lr=0.5, steps=3000)
    assert hist["train_loss"][-1] > 0.45
    assert accuracy(params, Xv, yv) < 0.85

def test_random_init_solves_xor_and_separates_units():
    (X, y), (Xv, yv) = _data()
    params, _ = train(random_init(5, np.random.default_rng(0)), X, y, 0.5, 3000)
    assert accuracy(params, Xv, yv) > 0.95
    assert symmetry_gap(params) > 0.5

def test_near_symmetric_init_eventually_breaks_symmetry_and_solves_xor():
    (X, y), (Xv, yv) = _data()
    params, _ = train(near_symmetric_init(5, np.random.default_rng(0), eps=1e-3),
                      X, y, 0.5, 8000)
    assert accuracy(params, Xv, yv) > 0.9
    assert symmetry_gap(params) > 1e3 * 1e-3

def test_smaller_perturbation_means_longer_plateau():
    (X, y), _ = _data()

    def steps_to_escape(eps):
        _, h = train(near_symmetric_init(5, np.random.default_rng(0), eps=eps),
                     X, y, 0.5, 8000)
        below = np.flatnonzero(h["train_loss"] < 0.3)
        return below[0] if below.size else np.inf

    assert steps_to_escape(1e-1) < steps_to_escape(1e-3) < steps_to_escape(1e-6)