import math
import numpy as np
import pytest
from passk.eval.estimator import pass_at_k, pass_at_k_curve

def test_all_correct_is_one():
    assert pass_at_k(n=10, c=10, k=5) == pytest.approx(1.0)

def test_none_correct_is_zero():
    assert pass_at_k(n=10, c=0, k=5) == pytest.approx(0.0)

def test_k_equals_one_is_base_rate():
    # pass@1 == fraction correct
    assert pass_at_k(n=8, c=3, k=1) == pytest.approx(3 / 8)

def test_known_value_matches_chen_formula():
    # 1 - C(n-c, k)/C(n, k); n=5, c=2, k=2 -> 1 - C(3,2)/C(5,2) = 1 - 3/10 = 0.7
    assert pass_at_k(n=5, c=2, k=2) == pytest.approx(0.7)

def test_k_greater_than_n_minus_c_is_one():
    # if fewer than k incorrect exist, any k-subset must contain a correct one
    assert pass_at_k(n=5, c=4, k=2) == pytest.approx(1.0)

def test_raises_when_k_exceeds_n():
    with pytest.raises(ValueError):
        pass_at_k(n=4, c=1, k=5)

def test_matches_bruteforce_montecarlo_small_n():
    rng = np.random.default_rng(0)
    n, c, k = 12, 5, 4
    labels = np.array([1] * c + [0] * (n - c))
    hits = 0
    trials = 200_000
    for _ in range(trials):
        pick = rng.choice(n, size=k, replace=False)
        hits += int(labels[pick].any())
    mc = hits / trials
    assert pass_at_k(n=n, c=c, k=k) == pytest.approx(mc, abs=0.005)

def test_curve_is_monotone_nondecreasing():
    curve = pass_at_k_curve(n=16, c=4, ks=[1, 2, 4, 8, 16])
    vals = [curve[k] for k in [1, 2, 4, 8, 16]]
    assert all(b >= a - 1e-12 for a, b in zip(vals, vals[1:]))
