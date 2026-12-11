import csv
import numpy as np
from src.sweeps import FIELDS, run_many, run_one, wilson_interval, write_csv

def test_same_seed_gives_identical_results():
    a = run_one(k=3, scale=0.5, lr=0.5, steps=300, seed=7)
    b = run_one(k=3, scale=0.5, lr=0.5, steps=300, seed=7)
    assert a == b

def test_different_seeds_give_different_results():
    a = run_one(k=3, scale=0.5, lr=0.5, steps=300, seed=1)
    b = run_one(k=3, scale=0.5, lr=0.5, steps=300, seed=2)
    assert a["final_train_loss"] != b["final_train_loss"]

def test_parallel_matches_serial():
    configs = [dict(k=3, scale=0.5, lr=0.5, steps=200, seed=s) for s in range(6)]
    assert run_many(configs, workers=1) == run_many(configs, workers=2)

def test_one_hidden_unit_never_solves_xor():
    # One hidden unit gives a straight boundary: at most 3 of the 4 corners
    for seed in range(4):
        r = run_one(k=1, scale=0.5, lr=0.5, steps=3000, seed=seed)
        assert not r["solved"]
        assert r["test_acc"] < 0.8

def test_a_wide_network_solves_xor_from_random_inits():
    for seed in range(4):
        r = run_one(k=10, scale=0.5, lr=0.5, steps=3000, seed=seed)
        assert r["solved"]
        assert r["test_acc"] > 0.95

def test_wilson_interval_properties():
    lo, hi = wilson_interval(50, 100)
    assert 0.0 <= lo < 0.5 < hi <= 1.0
    lo0, hi0 = wilson_interval(0, 50)
    lo1, hi1 = wilson_interval(50, 50)
    assert lo0 == 0.0 and hi0 > 0.0         # 0 successes is not "impossible"
    assert hi1 == 1.0 and lo1 < 1.0
    narrow = wilson_interval(500, 1000)
    wide = wilson_interval(5, 10)
    assert (narrow[1] - narrow[0]) < (wide[1] - wide[0])

def test_wilson_interval_contains_p_at_edges():
    # 100/100 used to give hi = 0.9999999999999999 < p, which broke errorbar
    for n in range(1, 501):
        for s in (0, n):
            lo, hi = wilson_interval(s, n)
            p = s / n
            assert lo <= p <= hi

def test_write_csv_round_trip(tmp_path):
    rows = [run_one(k=2, scale=0.5, lr=0.5, steps=50, seed=s) for s in range(3)]
    path = tmp_path / "out.csv"
    write_csv(path, rows)
    with open(path) as f:
        read = list(csv.DictReader(f))
    assert [list(r) for r in read][0] == FIELDS
    assert len(read) == 3
    assert np.isclose(float(read[1]["test_acc"]), rows[1]["test_acc"])
def test_identical_init_stays_symmetric_and_does_not_solve():
    r = run_one(k=4, scale=0.5, lr=0.5, steps=200, seed=0, init="identical")
    assert r["init"] == "identical"
    assert r["final_gap"] < 1e-6
    assert not r["solved"]

def test_default_init_is_random():
    r = run_one(k=3, scale=0.5, lr=0.5, steps=50, seed=0)
    assert r["init"] == "random"
    assert r == run_one(k=3, scale=0.5, lr=0.5, steps=50, seed=0, init="random")
    assert r["final_gap"] > 1e-3

def test_write_csv_includes_init_column(tmp_path):
    rows = [run_one(k=2, scale=0.5, lr=0.5, steps=50, seed=0, init=i)
            for i in ("random", "identical")]
    path = tmp_path / "out.csv"
    write_csv(path, rows)
    with open(path) as f:
        read = list(csv.DictReader(f))
    assert FIELDS[0] == "init"
    assert [r["init"] for r in read] == ["random", "identical"]
