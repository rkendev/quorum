"""Unit tests for the seeded bootstrap CI behind the v1.1 confidence-rank flip."""

import math

from quorum.reasoning.metrics import bootstrap_mean_ci


def test_deterministic_for_fixed_seed():
    values = [0.8, 0.2, 0.5, 0.9, -0.1, 0.6, 0.3, 0.7]
    assert bootstrap_mean_ci(values) == bootstrap_mean_ci(values)


def test_identical_values_have_zero_width():
    ci = bootstrap_mean_ci([0.5, 0.5, 0.5, 0.5])
    assert ci["half_width"] == 0.0
    assert ci["low"] == ci["high"] == 0.5
    assert ci["n"] == 4


def test_nan_values_are_dropped_from_n():
    ci = bootstrap_mean_ci([0.5, 0.6, math.nan, 0.7])
    assert ci["n"] == 3


def test_undefined_below_two_real_values():
    for values in ([0.5], [math.nan, 0.5], [math.nan, math.nan]):
        ci = bootstrap_mean_ci(values)
        assert ci["half_width"] is None
        assert ci["low"] is None and ci["high"] is None


def test_interval_brackets_the_mean_and_has_nonneg_width():
    values = [0.9, 0.1, 0.4, 0.6, -0.2, 0.8]
    ci = bootstrap_mean_ci(values)
    mean = sum(values) / len(values)
    assert ci["low"] <= mean <= ci["high"]
    assert ci["half_width"] >= 0.0
