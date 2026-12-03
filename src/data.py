import numpy as np

# Corner coordinates and their XOR labels
CORNERS = np.array([[0.0, 0.0], [1.0, 1.0], [0.0, 1.0], [1.0, 0.0]])
CORNER_LABELS = np.array([0, 0, 1, 1])

def _sample_corners(n_per_corner, sigma, rng):
    # Draw n_per_corner samples from each corner, with gaussian noise
    # Returns X of shape (n_per_corner * 4, 2) and y of shape (n_per_corner * 4,)
    X = np.concatenate(
        [c + sigma * rng.normal(size=(n_per_corner, 2)) for c in CORNERS]
    )
    y = np.repeat(CORNER_LABELS, n_per_corner)
    return X, y

def make_xor_splits(
    n_train_per_corner = 50,
    n_val_per_corner = 25,
    n_test_per_corner = 50,
    sigma = 0.2,
    seed = 5
):
    # Generate noisy XOR data and return a dict of (X, y) splits
    # Same seed returns same data
    rng = np.random.default_rng(seed)
    splits = {}
    for name, n in (
        ("train", n_train_per_corner),
        ("val", n_val_per_corner),
        ("test", n_test_per_corner),
    ):
        X, y = _sample_corners(n, sigma, rng)
        order = rng.permutation(len(y))
        splits[name] = (X[order], y[order])
    return splits