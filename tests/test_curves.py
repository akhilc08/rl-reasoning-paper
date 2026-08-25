import math
import pytest
from passk.analysis.curves import large_k_delta, area_between, crossing_location

def test_large_k_delta():
    base = {1: 0.5, 256: 0.9}
    rl = {1: 0.6, 256: 0.7}
    assert large_k_delta(base, rl, 256) == pytest.approx(0.2)

def test_area_uniform_gap_equals_delta_times_logwidth():
    # constant gap of 0.1 across k=1..16 -> area = 0.1 * (log2(16) - log2(1)) = 0.1*4
    base = {1: 0.6, 4: 0.7, 16: 0.8}
    rl = {1: 0.5, 4: 0.6, 16: 0.7}
    assert area_between(base, rl, [1, 4, 16]) == pytest.approx(0.1 * 4)

def test_area_sign_negative_when_rl_above():
    base = {1: 0.5, 16: 0.6}
    rl = {1: 0.7, 16: 0.8}
    assert area_between(base, rl, [1, 16]) < 0

def test_crossing_detected_between_grid_points():
    # RL above at small k, base above at large k -> crossing between 4 and 16
    base = {1: 0.40, 4: 0.50, 16: 0.80}
    rl = {1: 0.60, 4: 0.55, 16: 0.60}
    x = crossing_location(base, rl, [1, 4, 16])
    assert x is not None and 4 < x < 16

def test_no_crossing_returns_none():
    base = {1: 0.1, 4: 0.2, 16: 0.3}
    rl = {1: 0.5, 4: 0.6, 16: 0.7}
    assert crossing_location(base, rl, [1, 4, 16]) is None

def test_area_needs_two_points():
    with pytest.raises(ValueError):
        area_between({1: 0.5}, {1: 0.4}, [1])
