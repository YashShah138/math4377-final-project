import numpy as np
from src.data import make_xor_splits

def test_split_sizes_and_shapes():
    s = make_xor_splits()
    assert s["train"][0].shape == (200, 2) and s["train"][1].shape == (200,)
    assert s["val"][0].shape == (100, 2) and s["val"][1].shape == (100,)
    assert s["test"][0].shape == (200, 2) and s["test"][1].shape == (200,)
    
def test_labels_are_balanced_binary():
    s = make_xor_splits()
    for X, y in s.values():
        assert set(np.unique(y)) == {0, 1}
        assert y.sum() == len(y) // 2
        
def test_same_seed_returns_same_data():
    a = make_xor_splits(seed=1)
    b = make_xor_splits(seed=1)
    c = make_xor_splits(seed=2)
    assert np.array_equal(a["train"][0], b["train"][0])
    assert not np.array_equal(a["train"][0], c["train"][0])
    
def test_xor_not_separable_by_line():
    X, y = make_xor_splits(sigma=0.0)["train"]
    assert np.allclose(X[y==0].mean(axis=0), [0.5, 0.5])
    assert np.allclose(X[y==1].mean(axis=0), [0.5, 0.5])