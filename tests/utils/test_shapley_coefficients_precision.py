"""Regression checks for finite Shapley coefficients near binary64 limits."""

import math

import numpy as np
import pytest

from shap.utils import shapley_coefficients


@pytest.mark.parametrize("n", [1, 2, 7, 50, 1000, 1020, 1040, 1100])
def test_shapley_coefficients_match_exact_integer_binomial(n):
    expected = np.array([1 / (n * math.comb(n - 1, i)) for i in range(n)])
    actual = shapley_coefficients(n)

    np.testing.assert_array_equal(actual, expected)
    np.testing.assert_array_equal(actual, actual[::-1])


def test_shapley_coefficients_retains_representable_subnormal_center():
    n = 1040
    actual = shapley_coefficients(n)

    assert 0 < actual[n // 2] < np.finfo(np.float64).tiny


@pytest.mark.parametrize("size", [np.int64(50), np.int32(50), np.uint64(50), np.array(50)])
def test_shapley_coefficients_supports_numpy_integer_size(size):
    actual = shapley_coefficients(size)
    expected = np.array([1 / (50 * math.comb(49, i)) for i in range(50)])

    np.testing.assert_array_equal(actual, expected)


def test_shapley_coefficients_empty_is_unchanged():
    actual = shapley_coefficients(0)
    assert actual.shape == (0,)
    assert actual.dtype == np.float64


@pytest.mark.parametrize("size, error", [(-1, ValueError), (3.5, TypeError), ((2, 3), TypeError), (True, TypeError)])
def test_shapley_coefficients_invalid_size_is_rejected(size, error):
    with pytest.raises(error):
        shapley_coefficients(size)
