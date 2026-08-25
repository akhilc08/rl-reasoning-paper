# tests/test_cover_tau.py
import pytest
from passk.eval.cover_tau import is_covered, cover_at_tau

def test_lucky_guess_not_covered():
    # one lucky correct among 256 -> p_hat ~ 0.004, far below tau=0.5 -> NOT covered
    assert is_covered(n=256, c=1, tau=0.5) is False

def test_reliable_problem_covered():
    assert is_covered(n=10, c=8, tau=0.5) is True

def test_threshold_is_inclusive():
    # c/n == tau counts as covered
    assert is_covered(n=10, c=5, tau=0.5) is True

def test_all_correct_covered_at_tau_one():
    assert is_covered(n=4, c=4, tau=1.0) is True

def test_dataset_cover_is_fraction():
    # 2 of 4 problems have c/n >= 0.5
    pp = [(10, 8), (10, 1), (10, 5), (10, 0)]
    assert cover_at_tau(pp, tau=0.5) == pytest.approx(0.5)

def test_invalid_tau_raises():
    with pytest.raises(ValueError):
        is_covered(n=10, c=5, tau=1.5)

def test_invalid_c_raises():
    with pytest.raises(ValueError):
        is_covered(n=10, c=11, tau=0.5)

def test_empty_dataset_raises():
    with pytest.raises(ValueError):
        cover_at_tau([], tau=0.5)
